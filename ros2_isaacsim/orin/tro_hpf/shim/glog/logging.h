// glog shim: logging to a null stream (messages are diagnostics only), CHECK macros kept.
#pragma once
#include <cstdlib>
#include <iostream>
struct NullStream { template <class T> NullStream& operator<<(const T&) { return *this; } };
#define LOG(sev) NullStream()
#define VLOG(n) NullStream()
#define VLOG_IF_EVERY_N(n, c, k) NullStream()
#define LOG_EVERY_N(s, n) NullStream()
#define CHECK(c) if (!(c)) { std::cerr << "CHECK failed: " #c << std::endl; std::abort(); } NullStream()
#define CHECK_NOTNULL(p) (p)
