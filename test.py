#!/usr/bin/env python3
"""Тесты корректности всех 4 реализаций (сборка + запуск + сверка с numpy.linalg.inv).

Запуск:  python3 test.py
Переменные окружения (если нужно):
  MPI_LAUNCH="mpirun -np {np}"   как запускать MPI (на СК можно "srun -n {np}")
  SKIP=pympi                     какие реализации пропустить (pthreads,omp,mpi,pympi)

Эталон - numpy.linalg.inv. Результат верен, если
  max|X - X_ref| / max|X_ref| <= tol  и  max|A X - I| <= tol * max(1, max|A|),
tol = max(1e-12, 100 * cond(A) * eps) (допуск растёт с числом обусловленности).
Вырожденные матрицы должны давать код возврата 2 и сообщение SINGULAR.
"""
import os
import shlex
import subprocess
import sys
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MPI_LAUNCH = os.environ.get("MPI_LAUNCH", "mpirun -np {np}")
SKIP = set(filter(None, os.environ.get("SKIP", "").split(",")))
THREADS = [1, 2, 3, 8]     # 8 потоков/7 процессов > числа строк у маленьких матриц - граничные случаи
PROCS = [1, 2, 3, 4, 7]
BUILD = {
    "pthreads": "gcc -O3 -march=native -pthread -o inv_pthreads inv_pthreads.c -lm",
    "omp": "gcc -O3 -march=native -fopenmp -o inv_omp inv_omp.c -lm",
    "mpi": "mpicc -O3 -march=native -o inv_mpi inv_mpi.c -lm",
}


def save(path, M):
    with open(path, "wb") as f:
        f.write(np.int32(M.shape[0]).astype("<i4").tobytes())
        f.write(np.ascontiguousarray(M, dtype="<f8").tobytes())


def load(path):
    n = int(np.fromfile(path, dtype="<i4", count=1)[0])
    return np.fromfile(path, dtype="<f8", count=n * n, offset=4).reshape(n, n)


def compare(A, X):
    ref = np.linalg.inv(A)
    tol = max(1e-12, 100 * np.linalg.cond(A) * np.finfo(float).eps)
    rel = np.abs(X - ref).max() / np.abs(ref).max()
    res = np.abs(A @ X - np.eye(len(A))).max()
    return rel <= tol and res <= tol * max(1.0, np.abs(A).max()), rel, res, tol


def cases():
    r = np.random.RandomState(42)
    perm = lambda n, s: np.eye(n)[np.random.RandomState(s).permutation(n)]
    i8 = np.arange(8)
    yield "1x1", np.array([[4.0]]), True
    yield "2x2 с нулём на диагонали", np.array([[0., 1.], [1., 0.]]), True
    yield "3x3 общего вида", np.array([[2., 1., 1.], [1., 3., 2.], [1., 0., 0.]]), True
    yield "5x5 перестановочная", perm(5, 1), True
    yield "5x5 единичная", np.eye(5), True
    yield "диагональная 6x6 (разные масштабы)", np.diag([1., -2., 3., 0.5, 1e3, 1e-3]), True
    for n in (7, 16, 33, 100, 257):
        yield "случайная %dx%d" % (n, n), r.uniform(-1, 1, (n, n)), True
    yield "диагональное преобладание 64x64", r.uniform(-1, 1, (64, 64)) + 64 * np.eye(64), True
    yield "перестановочная 40x40", perm(40, 6), True
    yield "Гильберта 8x8 (плохо обусловлена)", 1.0 / (i8[:, None] + i8[None, :] + 1.0), True
    yield "масштаб 1e6", 1e6 * r.uniform(-1, 1, (20, 20)), True
    yield "масштаб 1e-6", 1e-6 * r.uniform(-1, 1, (20, 20)), True
    yield "ВЫРОЖД.: [[1,2,3],[4,5,6],[7,8,9]] из вводной", np.array([[1., 2, 3], [4, 5, 6], [7, 8, 9]]), False
    yield "ВЫРОЖД.: нулевая 4x4", np.zeros((4, 4)), False
    M = r.uniform(-1, 1, (12, 12)); M[5] = M[2]
    yield "ВЫРОЖД.: две одинаковые строки 12x12", M, False
    M = r.randint(-5, 5, (9, 9)).astype(float); M[:, 4] = 2 * M[:, 1] - M[:, 7]
    yield "ВЫРОЖД.: линейно зависимые столбцы 9x9", M, False


def command(impl, path, out, par):
    if impl in ("pthreads", "omp"):
        return ["./inv_" + impl, path, str(par), "-o", out]
    launch = shlex.split(MPI_LAUNCH.format(np=par))
    if impl == "mpi":
        return launch + ["./inv_mpi", path, "-o", out]
    return launch + [sys.executable, "inv_mpi.py", path, "-o", out]


def run(cmd):
    return subprocess.run(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)


def main():
    for name, cmd in BUILD.items():
        if name not in SKIP:
            subprocess.run(shlex.split(cmd), cwd=HERE, check=True)
    impls = [i for i in ("pthreads", "omp", "mpi", "pympi") if i not in SKIP]
    pars = {"pthreads": THREADS, "omp": THREADS, "mpi": PROCS, "pympi": PROCS}
    total = fails = 0
    with tempfile.TemporaryDirectory() as d:
        path, out = os.path.join(d, "a.bin"), os.path.join(d, "x.bin")
        for name, A, invertible in cases():
            save(path, A)
            bad = []
            for impl in impls:
                for par in pars[impl]:
                    if os.path.exists(out):
                        os.remove(out)
                    p = run(command(impl, path, out, par))
                    total += 1
                    if invertible:
                        if p.returncode != 0:
                            ok, info = False, "код %d %s" % (p.returncode, p.stderr.strip()[:100])
                        else:
                            ok, rel, res, tol = compare(A, load(out))
                            info = "rel=%.1e res=%.1e tol=%.1e" % (rel, res, tol)
                    else:
                        ok, info = p.returncode == 2 and "SINGULAR" in p.stdout, "код %d" % p.returncode
                    if not ok:
                        fails += 1
                        bad.append("%s/%d: FAIL (%s)" % (impl, par, info))
            print("[%s] %s" % ("FAIL" if bad else " OK ", name))
            for b in bad:
                print("       ", b)
        # одинаковая сгенерированная матрица N -> одинаковая контрольная сумма во всех реализациях
        sums = {}
        for impl in impls:
            for par in (1, 4):
                p = run(command(impl, "300", out, par))
                line = [l for l in p.stdout.splitlines() if l.startswith("RESULT")]
                total += 1
                if line:
                    sums[(impl, par)] = float(line[0].split("checksum=")[1])
        ok = len(sums) == len(impls) * 2 and max(sums.values()) - min(sums.values()) < 1e-6
        fails += 0 if ok else 1
        print("[%s] генерируемая матрица N=300: контрольные суммы совпадают во всех реализациях" % (" OK " if ok else "FAIL"))
    print("\nВсего запусков: %d, провалено: %d" % (total, fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
