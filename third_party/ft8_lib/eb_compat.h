#include <string.h>
static inline char* eb_stpcpy(char* d, const char* s){ while((*d=*s)){d++;s++;} return d;}
#define stpcpy eb_stpcpy
