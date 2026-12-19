#!/usr/bin/env python3
"""Обращение матрицы методом Гаусса-Жордана (выбор ведущего по столбцу). Python + mpi4py (+ numpy).

Та же схема, что в inv_mpi.c: строки расширенной матрицы [A|I] распределены циклически
(строка i -> процесс i mod P). Шаг k: allreduce(MAXLOC) выбирает ведущую строку; её владелец нормирует
строку и делает Bcast; прежняя строка k пересылается владельцу ведущей строки; каждый процесс
вычитает ведущую строку из своих строк (векторно, через numpy).

Запуск:  mpirun -np P python3 inv_mpi.py N|file.bin [-o out.bin]
Вход: размер N (матрица генерируется так же, как в C-версиях) или бинарный файл (int32 n + n*n double).
"""
import os
import sys
import time
import numpy as np
from mpi4py import MPI

SING_EPS = 1e-12


def gen_rows(rows, n):
    """Строки матрицы с номерами rows - тот же hash-генератор, что и в C (uint64 с переполнением)."""
    with np.errstate(over="ignore"):
        idx = (rows.astype(np.uint64)[:, None] * np.uint64(n) + np.arange(n, dtype=np.uint64)[None, :])
        x = idx + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return 2.0 * (x >> np.uint64(11)).astype(np.float64) / 9007199254740992.0 - 1.0


def main():
    comm = MPI.COMM_WORLD
    rank, P = comm.Get_rank(), comm.Get_size()
    if len(sys.argv) < 2:
        if rank == 0:
            print("usage: inv_mpi.py N|file.bin [-o out.bin]", file=sys.stderr)
        return 1
    arg, out = sys.argv[1], None
    if "-o" in sys.argv:
        out = sys.argv[sys.argv.index("-o") + 1]

    my = None
    if arg.isdigit():
        n = int(arg)
        my = np.arange(rank, n, P)
        A0 = gen_rows(my, n) if len(my) else np.zeros((0, n))
    else:
        n = int(np.fromfile(arg, dtype="<i4", count=1)[0])
        my = np.arange(rank, n, P)
        A0 = np.array(np.memmap(arg, dtype="<f8", mode="r", offset=4, shape=(n, n))[rank::P])
    nloc, W2 = len(my), 2 * n
    L = np.zeros((nloc, W2))
    L[:, :n] = A0
    L[np.arange(nloc), n + my] = 1.0
    gmax = comm.allreduce(float(np.abs(A0).max()) if nloc else 0.0, op=MPI.MAX)
    tol = SING_EPS * gmax

    singular = False
    comm.Barrier()
    t0 = time.perf_counter()
    for k in range(n):
        l0 = 0 if k <= rank else (k - rank + P - 1) // P      # первая локальная строка с номером >= k
        if l0 < nloc:
            col = np.abs(L[l0:, k])
            a = int(col.argmax())
            cand = (float(col[a]), rank + (l0 + a) * P)
        else:
            cand = (-1.0, n)
        v, p = comm.allreduce(cand, op=MPI.MAXLOC)
        if v <= tol:
            singular = True
            break
        ok, op = k % P, p % P                                  # ok - владелец строки k, op - владелец ведущей
        buf = np.empty(W2 - k)
        if rank == op:
            row = L[p // P, k:]
            buf[:] = row / row[0]
            buf[0] = 1.0
        if p != k:                                             # на место строки p идёт прежняя строка k
            if ok == op:
                if rank == ok:
                    L[p // P, k:] = L[k // P, k:]
            elif rank == ok:
                comm.Send(np.ascontiguousarray(L[k // P, k:]), dest=op, tag=1)
            elif rank == op:
                tmp = np.empty(W2 - k)
                comm.Recv(tmp, source=ok, tag=1)
                L[p // P, k:] = tmp
        comm.Bcast(buf, root=op)
        if rank == ok:
            L[k // P, k:] = buf
        if nloc:
            f = L[:, k].copy()
            if rank == ok:
                f[k // P] = 0.0
            L[:, k:] -= np.multiply.outer(f, buf)              # исключение во всех локальных строках
    comm.Barrier()
    dt = time.perf_counter() - t0
    tmax = comm.reduce(dt, op=MPI.MAX, root=0)
    if singular:
        if rank == 0:
            print("SINGULAR matrix (n=%d)" % n)
        return 2

    # проверка: y = X*x (собираем весь y), затем A*y - x на своих строках
    x = 1.0 + (np.arange(n) % 7)
    X = L[:, n:]
    y = np.zeros(n)
    y[my] = X @ x
    comm.Allreduce(MPI.IN_PLACE, y, op=MPI.SUM)
    lerr = float(np.abs(A0 @ y - x[my]).max()) if nloc else 0.0
    gerr = comm.reduce(lerr, op=MPI.MAX, root=0)
    gsum = comm.reduce(float(X.sum()), op=MPI.SUM, root=0)
    if out:
        parts = comm.gather(np.ascontiguousarray(X), root=0)
        if rank == 0:
            inv = np.empty((n, n))
            for r in range(P):
                inv[r::P] = parts[r]
            with open(out, "wb") as fo:
                fo.write(np.int32(n).astype("<i4").tobytes())
                fo.write(inv.astype("<f8").tobytes())
    if rank == 0:
        print("RESULT impl=pympi n=%d procs=%d time=%.6f check_err=%.2e checksum=%.10e" % (n, P, tmax, gerr / 7.0, gsum))
    return 0


if __name__ == "__main__":
    sys.exit(main())
