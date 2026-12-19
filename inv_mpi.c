/* Обращение матрицы методом Гаусса-Жордана (выбор ведущего по столбцу). C + MPI.
 * Строки расширенной матрицы [A|I] распределены по процессам циклически (строка i -> процесс i mod P).
 * Шаг k: Allreduce(MAXLOC) выбирает ведущую строку; её владелец нормирует строку и рассылает (Bcast);
 * прежняя строка k пересылается владельцу ведущей строки; каждый процесс вычитает ведущую строку
 * из своих строк.
 *
 * Сборка:  mpicc -O3 -march=native -o inv_mpi inv_mpi.c -lm
 * Запуск:  mpirun -np P ./inv_mpi N|file.bin [-o out.bin]
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <ctype.h>
#include <time.h>

/* ---- общий для всех версий код: матрица и проверка ----
 * Вход: либо размер N (матрица генерируется детерминированно: A[i][j] = hash(i*N+j) в [-1,1],
 * одинаково во всех 4 версиях), либо путь к бинарному файлу (int32 n + n*n double по строкам).
 * Вырожденной считаем матрицу, если ведущий элемент <= 1e-12 * max|A| (код возврата 2). */
#define SING_EPS 1e-12
static uint64_t hash64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static double gen_elem(uint64_t idx) { return 2.0 * (double)(hash64(idx) >> 11) / 9007199254740992.0 - 1.0; }
static int is_number(const char *s) { for (; *s; s++) if (!isdigit((unsigned char)*s)) return 0; return 1; }
static void die(const char *m) { fprintf(stderr, "ERROR: %s\n", m); exit(1); }
__attribute__((unused)) static double wtime(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
/* размер матрицы по аргументу (число или файл) */
static int get_n(const char *arg) {
    if (is_number(arg)) return atoi(arg);
    FILE *f = fopen(arg, "rb"); int32_t n;
    if (!f || fread(&n, 4, 1, f) != 1) die("cannot read input file");
    fclose(f); return n;
}
/* строка g матрицы (n чисел) -> dst; f = открытый файл или NULL (тогда генерируем) */
static void get_row(FILE *f, int n, int g, double *dst) {
    if (f) {
        if (fseek(f, 4L + (long)g * n * 8L, SEEK_SET) || fread(dst, 8, n, f) != (size_t)n) die("read error");
    } else for (int j = 0; j < n; j++) dst[j] = gen_elem((uint64_t)g * n + j);
}
static void save_header(FILE *f, int n) { int32_t n32 = n; fwrite(&n32, 4, 1, f); }
/* Проверка результата: ||A*(X*x) - x||_max / ||x||_max для x_j = 1 + (j mod 7). Стоимость O(n^2). */
static double xvec(int j) { return 1.0 + (j % 7); }

#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &P);
    if (argc < 2) { if (!rank) fprintf(stderr, "usage: inv_mpi N|file.bin [-o out.bin]\n"); MPI_Finalize(); return 1; }
    const char *out = NULL;
    for (int i = 2; i < argc; i++) if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];

    const int n = get_n(argv[1]);
    const size_t W2 = 2 * (size_t)n;
    const int nloc = (n + P - 1 - rank) / P;                 /* сколько строк у этого процесса */
    double *L = calloc((size_t)(nloc ? nloc : 1) * W2, 8);   /* локальные строки [A|I] */
    double *A0 = malloc((size_t)(nloc ? nloc : 1) * n * 8);  /* копия исходных строк - для проверки */
    double *buf = malloc(W2 * 8);
    if (!L || !A0 || !buf) die("out of memory");
    FILE *f = is_number(argv[1]) ? NULL : fopen(argv[1], "rb");
    double mx = 0;
    for (int l = 0; l < nloc; l++) {
        int g = rank + l * P;
        get_row(f, n, g, L + l * W2);
        L[l * W2 + n + g] = 1.0;
        memcpy(A0 + (size_t)l * n, L + l * W2, n * 8);
        for (int j = 0; j < n; j++) if (fabs(L[l * W2 + j]) > mx) mx = fabs(L[l * W2 + j]);
    }
    if (f) fclose(f);
    double gmx; MPI_Allreduce(&mx, &gmx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double tol = SING_EPS * gmx;

    struct { double v; int i; } mine, best;
    int singular = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int k = 0; k < n; k++) {
        int l0 = (k <= rank) ? 0 : (k - rank + P - 1) / P;   /* первая локальная строка с номером >= k */
        mine.v = -1.0; mine.i = n;
        for (int l = l0; l < nloc; l++) {
            double v = fabs(L[l * W2 + k]);
            if (v > mine.v) { mine.v = v; mine.i = rank + l * P; }
        }
        MPI_Allreduce(&mine, &best, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
        if (best.v <= tol) { singular = 1; break; }

        const int p = best.i, ok = k % P, op = p % P;        /* ok - владелец строки k, op - владелец ведущей */
        const size_t len = W2 - k;
        if (rank == op) {                                    /* нормированная ведущая строка -> buf */
            const double *rp = L + (size_t)(p / P) * W2;
            double piv = rp[k];
            for (size_t j = k; j < W2; j++) buf[j] = rp[j] / piv;
            buf[k] = 1.0;
        }
        if (p != k) {                                        /* на место строки p идёт прежняя строка k */
            if (ok == op) {
                if (rank == ok) memcpy(L + (size_t)(p / P) * W2 + k, L + (size_t)(k / P) * W2 + k, len * 8);
            } else if (rank == ok) {
                MPI_Send(L + (size_t)(k / P) * W2 + k, (int)len, MPI_DOUBLE, op, 1, MPI_COMM_WORLD);
            } else if (rank == op) {
                MPI_Recv(L + (size_t)(p / P) * W2 + k, (int)len, MPI_DOUBLE, ok, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        }
        MPI_Bcast(buf + k, (int)len, MPI_DOUBLE, op, MPI_COMM_WORLD);
        if (rank == ok) memcpy(L + (size_t)(k / P) * W2 + k, buf + k, len * 8);

        for (int l = 0; l < nloc; l++) {                     /* исключение в локальных строках */
            if (rank + l * P == k) continue;
            double *r = L + l * W2; const double fct = r[k];
            if (fct == 0.0) continue;
            for (size_t j = k; j < W2; j++) r[j] -= fct * buf[j];
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double dt = MPI_Wtime() - t0, tmax;
    MPI_Reduce(&dt, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (singular) { if (!rank) printf("SINGULAR matrix (n=%d)\n", n); MPI_Finalize(); return 2; }

    /* проверка: y = X*x (собираем весь y), затем A*y - x на своих строках */
    double *y = calloc(n, 8), lsum = 0, lerr = 0, gsum, gerr;
    for (int l = 0; l < nloc; l++) {
        double s = 0;
        for (int j = 0; j < n; j++) { s += L[l * W2 + n + j] * xvec(j); lsum += L[l * W2 + n + j]; }
        y[rank + l * P] = s;
    }
    MPI_Allreduce(MPI_IN_PLACE, y, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for (int l = 0; l < nloc; l++) {
        double s = 0;
        for (int j = 0; j < n; j++) s += A0[(size_t)l * n + j] * y[j];
        double e = fabs(s - xvec(rank + l * P)); if (e > lerr) lerr = e;
    }
    MPI_Reduce(&lsum, &gsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&lerr, &gerr, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (out) {                                               /* сбор обратной матрицы на процессе 0 */
        double *loc = malloc((size_t)(nloc ? nloc : 1) * n * 8);
        for (int l = 0; l < nloc; l++) memcpy(loc + (size_t)l * n, L + l * W2 + n, n * 8);
        int *cnt = NULL, *disp = NULL; double *all = NULL;
        if (!rank) {
            cnt = malloc(P * sizeof(int)); disp = malloc(P * sizeof(int)); int d = 0;
            for (int r = 0; r < P; r++) { cnt[r] = ((n + P - 1 - r) / P) * n; disp[r] = d; d += cnt[r]; }
            all = malloc((size_t)n * n * 8);
        }
        MPI_Gatherv(loc, nloc * n, MPI_DOUBLE, all, cnt, disp, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (!rank) {
            FILE *fo = fopen(out, "wb"); if (!fo) die("cannot open output");
            save_header(fo, n);
            for (int g = 0; g < n; g++) fwrite(all + disp[g % P] + (size_t)(g / P) * n, 8, n, fo);
            fclose(fo);
        }
    }
    if (!rank) printf("RESULT impl=mpi n=%d procs=%d time=%.6f check_err=%.2e checksum=%.10e\n", n, P, tmax, gerr / 7.0, gsum);
    MPI_Finalize();
    return 0;
}
