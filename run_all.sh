#!/bin/bash
# Замеры времени по числу потоков/процессов (на вычислительном узле, после salloc).
#
#   bash run_all.sh threads [N]   pthreads и OpenMP, 1..48 потоков        (salloc -N 1 -p tornado)
#   bash run_all.sh mpi [N]       C+MPI и Python+MPI, 1..112 процессов    (salloc -N 4 --ntasks-per-node=28 -p tornado)
#
# N - размер матрицы (по умолчанию 2400; для Python+MPI берётся N/2, он медленнее).
# Каждая конфигурация запускается 3 раза. Вывод - строки RESULT (дублируются в results_<режим>.txt).
# MPI запускается через MPI_LAUNCH (по умолчанию "mpirun -np {np}", на СК можно "srun -n {np}").
MODE=${1:-threads}; N=${2:-2400}; PYN=$((N / 2))
MPI_LAUNCH=${MPI_LAUNCH:-"mpirun -np {np}"}
cd "$(dirname "$0")"
OUT=results_$MODE.txt; : > $OUT
if [ "$MODE" = threads ]; then
  gcc -O3 -march=native -pthread -o inv_pthreads inv_pthreads.c -lm || exit 1
  gcc -O3 -march=native -fopenmp -o inv_omp inv_omp.c -lm || exit 1
  export OMP_PROC_BIND=close OMP_PLACES=threads
  for impl in pthreads omp; do
    for t in 1 2 4 8 12 16 24 32 40 48; do
      for r in 1 2 3; do ./inv_$impl $N $t | tee -a $OUT; done
    done
  done
else
  mpicc -O3 -march=native -o inv_mpi inv_mpi.c -lm || exit 1
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # по одному потоку на процесс
  for p in 1 2 4 8 14 28 56 84 112; do
    for r in 1 2 3; do eval "${MPI_LAUNCH//\{np\}/$p} ./inv_mpi $N" | tee -a $OUT; done
  done
  for p in 1 2 4 8 14 28 56 84 112; do
    for r in 1 2 3; do eval "${MPI_LAUNCH//\{np\}/$p} python3 inv_mpi.py $PYN" | tee -a $OUT; done
  done
fi
echo "Готово, результаты в $OUT"
