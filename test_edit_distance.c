#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "edit_distance.h"
static double now_ms()
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec*1000+(double)t.tv_nsec/1e6;
}

static int compute_distance(const char *str1,const char *str2,size_t len)
{
    int *prev = (int *)malloc((len + 1) * sizeof(int));
    int *curr = (int *)malloc((len + 1) * sizeof(int));

    // Initialize first row: dp[0][j] = j
    for (size_t j = 0; j <= len; j++) {
        prev[j] = j;
    }

    for (size_t i = 1; i <= len; i++) 
    {
        curr[0] = i;  // dp[i][0] = i
        
        for (size_t j = 1; j <= len; j++) 
        {
            int cost = (str1[j-1] != str2[i-1]) ? 1 : 0;
            int min_val = prev[j-1] + cost;

            if (curr[j-1] + 1 < min_val)
            {   
                min_val = curr[j-1] + 1;
            }
            if (prev[j] + 1 < min_val) 
            {
                min_val = prev[j] + 1;
            }

            curr[j] = min_val;
        }
        // Swap prev and curr
        int *temp = prev;
        prev = curr;
        curr = temp;
    }

    int result = prev[len];
    free(prev);
    free(curr);
    return result;
}
void gen_random_string(char *s, int len) {
    const char charset[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    int charset_size = sizeof(charset) - 1;

    for (int i = 0; i < len; i++) {
        s[i] = charset[rand() % charset_size];
    }
    s[len] = '\0'; 
}
int main()
{
    srand(time(NULL));

    //check performance
    char *str1 = malloc(10000 + 1);
    char *str2 = malloc(10000 + 1);

    gen_random_string(str1, 10000);
    gen_random_string(str2, 10000);
    double t1 = now_ms();
    compute_distance(str1, str2, 10000);
    double t2 = now_ms();
    printf("Time taken for 10000-length strings: %.2f ms\n", t2 - t1);

    t1= now_ms();
    parallel_edit_distance(str1, str2, 10000);
    t2 = now_ms();
    printf("Time taken for 10000-length strings: %.2f ms\n", t2 - t1);
    


    //check correctness
    for (size_t i = 1; i < 5000; i++) {

    char *str1 = malloc(i + 1);
    char *str2 = malloc(i + 1);

    gen_random_string(str1, i);
    gen_random_string(str2, i);

    int a = parallel_edit_distance(str1, str2, i);
    int b = compute_distance(str1, str2, i);

    if (a != b) {
        printf("FAIL at i=%zu: %d != %d\n", i, a, b);
        exit(1);
    }
    else {
        printf("PASS at i=%zu: %d == %d\n", i, a, b);
    }

    free(str1);
    free(str2);
}
   
    return 0;
    
}
