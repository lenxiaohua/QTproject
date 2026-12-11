// ============================================================================
//  OrtMinGWCompat.h —— 让 MinGW/GCC 能编过 onnxruntime_c_api.h
//
//  为什么需要这个文件：
//  ONNX Runtime 官方发布的 Windows 包是 MSVC 编的，它的头文件默认
//  「Windows 上一定有 MSVC 的扩展」——具体是两处：
//
//    1) #define ORT_API_CALL _stdcall
//       _stdcall 是 MSVC 关键字，GCC 只认 __stdcall。
//    2) #include <specstrings.h> 之后直接使用 _Frees_ptr_opt_、_Ret_maybenull_
//       这些 SAL 注解，但 MinGW-w64 的 specstrings.h 里并没有定义它们。
//
//  x64 上 stdcall 就是默认调用约定，两种写法完全等价；SAL 注解对编译器
//  没有语义作用，留空即可。所以补齐定义就能编，不需要改 ORT 自己的头文件。
//
//  用法：必须在 #include <onnxruntime_cxx_api.h> **之前** include 本文件。
//  对 MSVC 完全无副作用（下面的宏都带 #ifndef 且限定 __MINGW32__）。
// ============================================================================

#pragma once

#if defined(__MINGW32__)

// 1) 调用约定
#ifndef _stdcall
#define _stdcall __stdcall
#endif

// 2) SAL 注解：取非 Windows 分支那套空定义。
//    逐个 #ifndef，避免和 MinGW 已提供的定义冲突。
#ifndef _In_
#define _In_
#endif
#ifndef _In_z_
#define _In_z_
#endif
#ifndef _In_opt_
#define _In_opt_
#endif
#ifndef _In_opt_z_
#define _In_opt_z_
#endif
#ifndef _Out_
#define _Out_
#endif
#ifndef _Outptr_
#define _Outptr_
#endif
#ifndef _Out_opt_
#define _Out_opt_
#endif
#ifndef _Inout_
#define _Inout_
#endif
#ifndef _Inout_opt_
#define _Inout_opt_
#endif
#ifndef _Frees_ptr_opt_
#define _Frees_ptr_opt_
#endif
#ifndef _Ret_maybenull_
#define _Ret_maybenull_
#endif
#ifndef _Ret_notnull_
#define _Ret_notnull_
#endif
#ifndef _Check_return_
#define _Check_return_
#endif
#ifndef _Outptr_result_maybenull_
#define _Outptr_result_maybenull_
#endif
#ifndef _In_reads_
#define _In_reads_(X)
#endif
#ifndef _Inout_updates_
#define _Inout_updates_(X)
#endif
#ifndef _Out_writes_
#define _Out_writes_(X)
#endif
#ifndef _Inout_updates_all_
#define _Inout_updates_all_(X)
#endif
#ifndef _Out_writes_bytes_all_
#define _Out_writes_bytes_all_(X)
#endif
#ifndef _Out_writes_all_
#define _Out_writes_all_(X)
#endif
#ifndef _Success_
#define _Success_(X)
#endif
#ifndef _Outptr_result_buffer_maybenull_
#define _Outptr_result_buffer_maybenull_(X)
#endif
#ifndef ORT_ALL_ARGS_NONNULL
#define ORT_ALL_ARGS_NONNULL
#endif

#endif // __MINGW32__
