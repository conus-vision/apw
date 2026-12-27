#pragma once
#include "common.cuh"

bool ggml_cuda_vram_enabled();
bool ggml_cuda_vram_tensor(const ggml_tensor * tensor);
size_t ggml_cuda_vram_size(const ggml_tensor * tensor);
bool ggml_cuda_vram_init(ggml_tensor * tensor);
void ggml_cuda_vram_release(void * base, size_t bytes);
bool ggml_cuda_vram_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * out);
void ggml_cuda_vram_profile(int profile);
void ggml_cuda_vram_set_stage(int prefill);
int ggml_cuda_vram_stage();
void ggml_cuda_vram_stats(uint64_t * values);
void ggml_cuda_vram_validate(const char * native_dir, uint64_t * counts, double * errors);
void ggml_cuda_vram_plain_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * out);
