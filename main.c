#include "edit_distance.h"
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>

static double now_ms()
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (double)t.tv_sec*1000+(double)t.tv_nsec/1e6;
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
    char str1[1000001];
    char str2[1000001];
    gen_random_string(str1, 1000000);
    gen_random_string(str2, 1000000);
    double begin = now_ms();
    int a=parallel_edit_distance(str1, str2, 1000000);
    double end = now_ms();
    printf("Edit distance: %d, Time taken: %f ms\n", a, end - begin);
}