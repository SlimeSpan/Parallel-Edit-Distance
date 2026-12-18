CC := $(shell command -v clang 2>/dev/null || command -v gcc)

CFLAGS := -march=native -O3 -mavx2 -pthread

lab7: main.c edit_distance.c
	$(CC) $(CFLAGS) main.c edit_distance.c -o lab7