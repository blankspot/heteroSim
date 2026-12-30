/*
 * Unversioned LD_PRELOAD VFS Redirector for /sys/class/kfd/kfd/topology
 *
 * Kept separate from versioned libfake_hip.so (which uses --version-script=fake_hip.map)
 * so glibc-versioned callers like librccl.so (`alt_rsmi.cc`) resolve opendir/open/fopen
 * cleanly inside CPU-only analysis containers without touching host sysfs.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int rewrite_kfd_path(const char* orig, char* buf, size_t bufsz) {
    if (!orig) return 0;
    const char* root = getenv("HSIM_FAKE_KFD_SYSFS");
    if (!root || !root[0]) return 0;
    static const char* p1 = "/sys/class/kfd/kfd/topology";
    static const char* p2 = "/sys/devices/virtual/kfd/kfd/topology";
    size_t l1 = strlen(p1), l2 = strlen(p2);
    if (strncmp(orig, p1, l1) == 0 && (orig[l1] == '\0' || orig[l1] == '/')) {
        snprintf(buf, bufsz, "%s%s", root, orig + l1);
        return 1;
    }
    if (strncmp(orig, p2, l2) == 0 && (orig[l2] == '\0' || orig[l2] == '/')) {
        snprintf(buf, bufsz, "%s%s", root, orig + l2);
        return 1;
    }
    return 0;
}

DIR* opendir(const char* name) {
    static DIR* (*real_opendir)(const char*) = NULL;
    if (!real_opendir) real_opendir = dlsym(RTLD_NEXT, "opendir");
    char mapped[512];
    if (rewrite_kfd_path(name, mapped, sizeof(mapped))) return real_opendir(mapped);
    return real_opendir(name);
}

int open(const char* pathname, int flags, ...) {
    static int (*real_open)(const char*, int, ...) = NULL;
    if (!real_open) real_open = dlsym(RTLD_NEXT, "open");
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    char mapped[512];
    const char* target = rewrite_kfd_path(pathname, mapped, sizeof(mapped)) ? mapped : pathname;
    return real_open(target, flags, mode);
}

int open64(const char* pathname, int flags, ...) {
    static int (*real_open64)(const char*, int, ...) = NULL;
    if (!real_open64) real_open64 = dlsym(RTLD_NEXT, "open64");
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    char mapped[512];
    const char* target = rewrite_kfd_path(pathname, mapped, sizeof(mapped)) ? mapped : pathname;
    return real_open64(target, flags, mode);
}

FILE* fopen(const char* pathname, const char* mode) {
    static FILE* (*real_fopen)(const char*, const char*) = NULL;
    if (!real_fopen) real_fopen = dlsym(RTLD_NEXT, "fopen");
    char mapped[512];
    const char* target = rewrite_kfd_path(pathname, mapped, sizeof(mapped)) ? mapped : pathname;
    return real_fopen(target, mode);
}

FILE* fopen64(const char* pathname, const char* mode) {
    static FILE* (*real_fopen64)(const char*, const char*) = NULL;
    if (!real_fopen64) real_fopen64 = dlsym(RTLD_NEXT, "fopen64");
    char mapped[512];
    const char* target = rewrite_kfd_path(pathname, mapped, sizeof(mapped)) ? mapped : pathname;
    return real_fopen64(target, mode);
}

int access(const char* pathname, int mode) {
    static int (*real_access)(const char*, int) = NULL;
    if (!real_access) real_access = dlsym(RTLD_NEXT, "access");
    char mapped[512];
    const char* target = rewrite_kfd_path(pathname, mapped, sizeof(mapped)) ? mapped : pathname;
    return real_access(target, mode);
}

int stat(const char* pathname, struct stat* statbuf) {
    static int (*real_stat)(const char*, struct stat*) = NULL;
    if (!real_stat) real_stat = dlsym(RTLD_NEXT, "stat");
    char mapped[512];
    const char* target = rewrite_kfd_path(pathname, mapped, sizeof(mapped)) ? mapped : pathname;
    return real_stat(target, statbuf);
}

int lstat(const char* pathname, struct stat* statbuf) {
    static int (*real_lstat)(const char*, struct stat*) = NULL;
    if (!real_lstat) real_lstat = dlsym(RTLD_NEXT, "lstat");
    char mapped[512];
    const char* target = rewrite_kfd_path(pathname, mapped, sizeof(mapped)) ? mapped : pathname;
    return real_lstat(target, statbuf);
}

int openat(int dirfd, const char* pathname, int flags, ...) {
    static int (*real_openat)(int, const char*, int, ...) = NULL;
    if (!real_openat) real_openat = dlsym(RTLD_NEXT, "openat");
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    char mapped[512];
    const char* target = rewrite_kfd_path(pathname, mapped, sizeof(mapped)) ? mapped : pathname;
    return real_openat(dirfd, target, flags, mode);
}
