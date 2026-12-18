#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <immintrin.h>
#include <stdint.h>
#include <unistd.h>
#include "edit_distance.h"

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define BLOCK_SIZE 2048


static void compute_block(
    int n_rows, int n_cols,
    const int *dp_top_row,
    const int *dp_left_col,
    int dp_corner,
    const char *s1,          
    const char *s2_rev_base,  
    size_t s2_len,            
    size_t start_col,        
    int *out_bottom_edge,
    int *out_right_edge,
    int *buf_curr,
    int *buf_prev1,
    int *buf_prev2)
{
    int *curr_row  = buf_curr  + 1;
    int *prev_row1 = buf_prev1 + 1;
    int *prev_row2 = buf_prev2 + 1;
    

    int total_diagonals = n_rows + n_cols - 1;

    for (int diag = 0; diag < total_diagonals; diag++) {
        int row_start = (diag < n_cols) ? 0 : (diag - n_cols + 1);
        int row_end   = (diag < n_rows) ? diag : (n_rows - 1);

        
        int vec_start = MAX(row_start, 1);
       

        int r = row_start;

        for (; r < vec_start && r <= row_end; r++) {
            int col = diag - r;
            int global_col = (int)start_col + col;
            int up, left, diag_val;
            if (r == 0) {
                up = dp_top_row[col];
                diag_val = (col == 0) ? dp_corner : dp_top_row[col - 1];
                left = (col == 0) ? dp_left_col[0] : prev_row1[0];
            } else {
                up = prev_row1[r - 1];
                if (col == 0) { diag_val = dp_left_col[r - 1]; left = dp_left_col[r]; }
                else { diag_val = prev_row2[r - 1]; left = prev_row1[r]; }
            }
            
            //compare char and get cost, s2 is reversed so the index is s2_len - 1 - global_col.
            int cost = (s1[r] != s2_rev_base[s2_len - 1 - global_col]);
            int val = diag_val + cost;
            if (left + 1 < val) val = left + 1;
            if (up + 1 < val) val = up + 1;
            curr_row[r] = val;
        }

        //AVX2
        // Core AVX2 anti-diagonal DP transition omitted to comply with university academic integrity policies.
        // Full source code and live demo available upon request during technical interviews.

        //end
        for (; r <= row_end; r++) {
            int col = diag - r;
            int global_col = (int)start_col + col;
            int up = prev_row1[r - 1], left, diag_val;
            if (col == 0) {
                diag_val = dp_left_col[r - 1];
                left = dp_left_col[r];
            } else {
                diag_val = prev_row2[r - 1];
                left = prev_row1[r];
            }
            int cost = (s1[r] != s2_rev_base[s2_len - 1 - global_col]);
            int val = diag_val + cost;
            if (left + 1 < val) val = left + 1;
            if (up + 1 < val) val = up + 1;
            curr_row[r] = val;
        }

       //store values for other blocks.
        int edge_row = diag - (n_cols - 1);
        if (edge_row >= row_start && edge_row <= row_end) out_right_edge[edge_row] = curr_row[edge_row];
        if (n_rows - 1 == row_end) out_bottom_edge[diag - (n_rows - 1)] = curr_row[n_rows - 1];


        //swap rows for next iteration
        int *tmp = prev_row2; 
        prev_row2 = prev_row1; 
        prev_row1 = curr_row; 
        curr_row = tmp;
    }
}

typedef struct {
    int nt; size_t len; int NB;
    const char *s1, *s2_rev;
    int *H, *V, *Verts, *Corners;
    pthread_barrier_t *bar;
} SharedData;

typedef struct 
{ 
    int id; 
    SharedData *sd; 
} WorkerArg;

void *worker(void *arg) {
    WorkerArg *wa = (WorkerArg*)arg;
    SharedData *sd = wa->sd;
    size_t buf_sz = (BLOCK_SIZE + 16) * sizeof(int);
    int *pc, *pp1, *pp2, *pd;
    posix_memalign((void**)&pc, 32, buf_sz);
    posix_memalign((void**)&pp1, 32, buf_sz);
    posix_memalign((void**)&pp2, 32, buf_sz);
    posix_memalign((void**)&pd, 32, buf_sz);
    memset(pc, 0x3f, buf_sz); memset(pp1, 0x3f, buf_sz); memset(pp2, 0x3f, buf_sz);

    int NB = sd->NB;
    for (int md = 0; md < 2 * NB - 1; md++) {
        int r_min = (md < NB) ? 0 : (md - NB + 1);
        int r_max = (md < NB) ? md : (NB - 1);
        for (int br = r_min; br <= r_max; br++) {
            if (br % sd->nt == wa->id) {
                int bc = md - br;
                size_t s_row = (size_t)br * BLOCK_SIZE;
                size_t s_col = (size_t)bc * BLOCK_SIZE;
                int b_r = (s_row + BLOCK_SIZE > sd->len) ? (int)(sd->len - s_row) : BLOCK_SIZE;
                int b_c = (s_col + BLOCK_SIZE > sd->len) ? (int)(sd->len - s_col) : BLOCK_SIZE;

                int *top = sd->H + s_col + 1;
                int *left = (bc == 0) ? (sd->V + s_row + 1) : (sd->Verts + (size_t)(br * NB + (bc - 1)) * BLOCK_SIZE);
                int *right = (bc < NB - 1) ? (sd->Verts + (size_t)(br * NB + bc) * BLOCK_SIZE) : pd;

                int corner;
                if (br == 0 && bc == 0) corner = 0;
                else if (br == 0) corner = (int)s_col;
                else if (bc == 0) corner = sd->V[s_row];
                else corner = sd->Corners[(br - 1) * NB + (bc - 1)];

                compute_block(b_r, b_c, top, left, corner, sd->s1 + s_row, sd->s2_rev, sd->len, s_col, top, right, pc, pp1, pp2);
                sd->Corners[br * NB + bc] = top[b_c - 1];
            }
        }
        pthread_barrier_wait(sd->bar);
    }
    free(pc); 
    free(pp1); 
    free(pp2);
    free(pd);
    return NULL;
}

int parallel_edit_distance(const char *str1, const char *str2, size_t len) {
    if (len == 0) return 0;
    
    
   // Pre-reverse str2 to enable contiguous SIMD loads without in-loop byte shuffling; 16-byte padding prevents out-of-bounds vector reads.
    char *s2_rev = malloc(len + 16);
    for (size_t i = 0; i < len; i++) 
    {
        s2_rev[i] = str2[len - 1 - i];
    }
    memset(s2_rev + len, 0, 16); 

    #ifdef _SC_NPROCESSORS_ONLN
        int nt = (int)sysconf(_SC_NPROCESSORS_ONLN);
        nt = MAX(nt - 1, 1);
       
    #else
        int nt = 8;
    #endif
    int NB = (len + BLOCK_SIZE - 1) / BLOCK_SIZE;

    int *Horizontal = malloc((len + 1) * sizeof(int));
    int *Vertical = malloc((len + 1) * sizeof(int));
    int *Curr = malloc((size_t)NB * NB * sizeof(int));
    int *Verts = malloc((size_t)NB * NB * BLOCK_SIZE * sizeof(int));
    for (size_t i = 0; i <= len; i++) 
    { 
        Horizontal[i] = i; 
        Vertical[i] = i; 
    }

    pthread_barrier_t b;
    pthread_barrier_init(&b, NULL, nt);
    SharedData sd = {nt, len, NB, str1, s2_rev, Horizontal, Vertical, Verts, Curr, &b};

    pthread_t ths[nt]; WorkerArg args[nt];
    for (int i = 0; i < nt; i++) {
        args[i] = (WorkerArg){i, &sd};
        pthread_create(&ths[i], NULL, worker, &args[i]);
    }
    for (int i = 0; i < nt; i++) 
    {
        pthread_join(ths[i], NULL);
    }
    int result = Horizontal[len];
    pthread_barrier_destroy(&b);
    free(Horizontal);
    free(Vertical); 
    free(Curr); 
    free(Verts); 
    free(s2_rev);
    return result;
}
