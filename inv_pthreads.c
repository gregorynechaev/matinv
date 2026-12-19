/* Обращение матрицы методом Гаусса-Жордана (выбор ведущего по столбцу). C + POSIX threads.
 * Потоки создаются один раз. На каждом шаге k: поток 0 ищет ведущий, меняет строки, нормирует
 * строку k -> барьер -> каждый поток вычитает строку k из своего блока строк -> барьер.
 *
 * Сборка:  gcc -O3 -march=native -pthread -o inv_pthreads inv_pthreads.c -lm
 * Запуск:  ./inv_pthreads N|file.bin [потоки] [-o out.bin]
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

#include <pthread.h>
/* читает всю матрицу A (n*n) */
static double *load_all(const char *arg, int *n_out) {
    int n = get_n(arg); double *A = malloc((size_t)n * n * 8);
    if (!A) die("out of memory");
    FILE *f = is_number(arg) ? NULL : fopen(arg, "rb");
    for (int i = 0; i < n; i++) get_row(f, n, i, A + (size_t)i * n);
    if (f) fclose(f);
    *n_out = n; return A;
}
/* расширенная матрица W = [A | I], размер n x 2n */
static double *make_aug(const double *A, int n, double *tol) {
    size_t W2 = 2 * (size_t)n; double *W = calloc((size_t)n * W2, 8), mx = 0;
    if (!W) die("out of memory");
    for (int i = 0; i < n; i++) {
        memcpy(W + i * W2, A + (size_t)i * n, n * 8); W[i * W2 + n + i] = 1.0;
        for (int j = 0; j < n; j++) if (fabs(A[(size_t)i * n + j]) > mx) mx = fabs(A[(size_t)i * n + j]);
    }
    *tol = SING_EPS * mx; return W;
}
static double check_inverse(const double *A, const double *W, int n) {
    size_t W2 = 2 * (size_t)n; double *y = malloc((size_t)n * 8), err = 0;
    for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; j++) s += W[i * W2 + n + j] * xvec(j); y[i] = s; }
    for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; j++) s += A[(size_t)i * n + j] * y[j];
        if (fabs(s - xvec(i)) > err) err = fabs(s - xvec(i)); }
    free(y); return err / 7.0;
}
static void finish(const char *impl, int n, int p, double t, const double *A, const double *W, const char *out) {
    size_t W2 = 2 * (size_t)n; double sum = 0;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) sum += W[i * W2 + n + j];
    if (out) { FILE *f = fopen(out, "wb"); if (!f) die("cannot open output"); save_header(f, n);
        for (int i = 0; i < n; i++) fwrite(W + i * W2 + n, 8, n, f);
        fclose(f); }
    printf("RESULT impl=%s n=%d procs=%d time=%.6f check_err=%.2e checksum=%.10e\n", impl, n, p, t, check_inverse(A, W, n), sum);
}

static int n, T, singular = 0;
static size_t W2;
static double *W, tol;
static pthread_barrier_t bar;

static void *worker(void *arg) {
    const int t = (int)(intptr_t)arg;
    const int lo = (int)((long)n * t / T), hi = (int)((long)n * (t + 1) / T);
    for (int k = 0; k < n; k++) {
        if (t == 0) {
            int p = k; double best = fabs(W[k * W2 + k]);
            for (int i = k + 1; i < n; i++) if (fabs(W[i * W2 + k]) > best) { best = fabs(W[i * W2 + k]); p = i; }
            if (best <= tol) singular = 1;
            else {
                double *rk = W + k * W2, *rp = W + p * W2;
                if (p != k) for (size_t j = k; j < W2; j++) { double x = rk[j]; rk[j] = rp[j]; rp[j] = x; }
                double piv = rk[k];
                for (size_t j = k + 1; j < W2; j++) rk[j] /= piv;
                rk[k] = 1.0;
            }
        }
        pthread_barrier_wait(&bar);
        if (singular) break;
        const double *rk = W + k * W2;
        for (int i = lo; i < hi; i++) {
            if (i == k) continue;
            double *ri = W + i * W2; const double f = ri[k];
            if (f == 0.0) continue;
            for (size_t j = k; j < W2; j++) ri[j] -= f * rk[j];
        }
        pthread_barrier_wait(&bar);
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) die("usage: inv_pthreads N|file.bin [threads] [-o out.bin]");
    const char *out = NULL; T = 1;
    for (int i = 2; i < argc; i++) { if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i]; else T = atoi(argv[i]); }
    if (T < 1) T = 1;
    double *A = load_all(argv[1], &n);
    W = make_aug(A, n, &tol); W2 = 2 * (size_t)n;
    pthread_t *th = malloc(T * sizeof(pthread_t));
    pthread_barrier_init(&bar, NULL, T);
    double t0 = wtime();
    for (intptr_t t = 1; t < T; t++) if (pthread_create(&th[t], NULL, worker, (void *)t)) die("pthread_create");
    worker((void *)0);
    for (int t = 1; t < T; t++) pthread_join(th[t], NULL);
    double t1 = wtime();
    if (singular) { printf("SINGULAR matrix (n=%d)\n", n); return 2; }
    finish("pthreads", n, T, t1 - t0, A, W, out);
    return 0;
}
