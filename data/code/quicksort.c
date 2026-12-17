/* Quicksort with a median-of-three pivot and insertion sort for small runs. */
#include <stddef.h>

static void swap(int *a, int *b) { int t = *a; *a = *b; *b = t; }

static void insertion(int *a, size_t lo, size_t hi) {
    size_t i;
    for (i = lo + 1; i <= hi; i++) {
        int key = a[i];
        size_t j = i;
        while (j > lo && a[j - 1] > key) { a[j] = a[j - 1]; j--; }
        a[j] = key;
    }
}

static size_t partition(int *a, size_t lo, size_t hi) {
    size_t mid = lo + (hi - lo) / 2;
    int pivot;
    if (a[lo] > a[mid]) swap(&a[lo], &a[mid]);
    if (a[lo] > a[hi]) swap(&a[lo], &a[hi]);
    if (a[mid] > a[hi]) swap(&a[mid], &a[hi]);
    pivot = a[mid];
    swap(&a[mid], &a[hi - 1]);
    {
        size_t i = lo, j = hi - 1;
        for (;;) {
            while (a[++i] < pivot) {}
            while (a[--j] > pivot) {}
            if (i >= j) break;
            swap(&a[i], &a[j]);
        }
        swap(&a[i], &a[hi - 1]);
        return i;
    }
}

void quicksort(int *a, size_t lo, size_t hi) {
    while (lo < hi) {
        if (hi - lo < 12) { insertion(a, lo, hi); return; }
        {
            size_t p = partition(a, lo, hi);
            if (p - lo < hi - p) { quicksort(a, lo, p - 1); lo = p + 1; }
            else { quicksort(a, p + 1, hi); hi = p - 1; }
        }
    }
}
