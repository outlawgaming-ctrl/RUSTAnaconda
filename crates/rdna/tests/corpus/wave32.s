// Cross-check corpus for anaconda-rdna (gfx1030, wave32). One instruction
// per line; comment lines start with "//". Written for this project.

// SOP2, with registers, inline constants, literals and specials.
s_add_u32 s0, s1, s2
s_add_u32 s0, s1, 0x12345678
s_sub_i32 s5, -16, 64
s_and_b64 s[2:3], s[4:5], exec
s_or_b32 exec_lo, exec_lo, vcc_lo
s_lshl_b32 s1, s2, 3
s_cselect_b64 s[0:1], -1, 0
s_mul_i32 s3, s4, 0xffff0000
s_bfe_u32 s0, s1, 0x80008
s_andn2_b32 s0, ttmp0, m0
s_xor_b64 s[0:1], ttmp[4:5], s[100:101]
s_add_u32 s0, s1, 0.5
s_add_u32 s0, s1, -4.0
s_add_u32 s0, s1, 0.15915494
s_pack_ll_b32_b16 s0, s1, s2
s_min_i32 s0, null, src_shared_base
// SOPK
s_movk_i32 s5, 0x1234
s_cmpk_eq_u32 s1, 0x8000
s_addk_i32 s2, 0xfff0
s_getreg_b32 s0, hwreg(HW_REG_MODE)
s_getreg_b32 s0, hwreg(HW_REG_HW_ID, 4, 8)
s_setreg_b32 hwreg(HW_REG_TRAPSTS, 0, 1), s3
s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 4), 0x5
s_setreg_imm32_b32 hwreg(HW_REG_MODE), 0x12345678
s_call_b64 s[0:1], 4
s_waitcnt_vscnt null, 0x3
// SOP1
s_mov_b32 s0, s1
s_mov_b64 s[2:3], exec
s_mov_b32 s0, 1.0
s_mov_b32 s0, 0x3e22f983
s_not_b32 s0, -1
s_brev_b32 s0, 0xf000000f
s_getpc_b64 s[0:1]
s_setpc_b64 s[4:5]
s_swappc_b64 s[0:1], s[2:3]
s_and_saveexec_b32 s0, vcc_lo
s_movrels_b32 s0, s8
s_bitset1_b32 s0, 5
s_sext_i32_i8 s0, s1
// SOPC
s_cmp_eq_u32 s1, 64
s_cmp_lg_i32 s0, 0x1000
s_cmp_lg_u64 s[0:1], s[2:3]
s_bitcmp1_b32 s0, 7
// SOPP: waitcnt fields, branches and messages.
s_nop 0
s_nop 7
s_endpgm
s_waitcnt vmcnt(0)
s_waitcnt lgkmcnt(0)
s_waitcnt expcnt(3)
s_waitcnt vmcnt(1) expcnt(2) lgkmcnt(3)
s_waitcnt vmcnt(63) lgkmcnt(0)
s_waitcnt 0
s_branch 5
s_branch -1
s_cbranch_scc0 -4
s_cbranch_vccz 32767
s_cbranch_execnz -32768
s_sendmsg sendmsg(MSG_INTERRUPT)
s_sendmsg sendmsg(MSG_GS, GS_OP_EMIT, 1)
s_sendmsg sendmsg(MSG_GS_DONE, GS_OP_NOP)
s_sendmsghalt sendmsg(MSG_INTERRUPT)
s_sleep 2
s_setprio 3
s_barrier
s_waitcnt_depctr 0xfffe
s_inst_prefetch 0x1
s_clause 0x3
s_round_mode 0x3
s_denorm_mode 0xf
s_code_end
// SMEM
s_load_dword s0, s[2:3], 0x0
s_load_dwordx4 s[4:7], s[2:3], 0x10
s_load_dwordx8 s[8:15], s[0:1], s4
s_load_dwordx16 s[16:31], s[2:3], 0x40 glc dlc
s_buffer_load_dword s0, s[4:7], 0x4
s_buffer_load_dwordx2 s[0:1], s[8:11], s5 offset:0x8
s_load_dword s1, s[2:3], -0x100
s_memtime s[0:1]
s_memrealtime s[2:3]
s_dcache_inv
s_gl1_inv
s_atc_probe 7, s[0:1], 0x10
// VOP2 with constants and literals.
v_add_f32_e32 v1, 1.0, v2
v_add_f32_e32 v1, 0x3fc00000, v2
v_add_f32_e32 v1, s5, v2
v_sub_f32_e32 v0, -2.0, v1
v_mul_f32_e32 v3, 0.15915494, v4
v_add_nc_u32_e32 v0, 64, v1
v_add_nc_u32_e32 v0, -16, v1
v_add_nc_u32_e32 v0, 0x1000, v1
v_and_b32_e32 v0, exec_lo, v1
v_cndmask_b32_e32 v0, v1, v2, vcc_lo
v_add_co_ci_u32_e32 v0, vcc_lo, v1, v2, vcc_lo
v_fmac_f32_e32 v0, v1, v2
v_fmamk_f32 v0, v1, 0x40490fdb, v2
v_fmaak_f32 v0, v1, v2, 0x3f000000
v_add_f16_e32 v0, 0x3c00, v1
v_add_f16_e32 v0, 0.5, v1
v_add_f16_e32 v0, 0x1234, v1
v_mul_lo_u16 v0, 0x1234, v1
v_ldexp_f16_e32 v0, v1, v2
v_pk_fmac_f16 v0, v1, v2
v_add_f32_e32 v255, v255, v255
// VOP1
v_mov_b32_e32 v0, v1
v_mov_b32_e32 v0, -4.0
v_mov_b32_e32 v0, 0x80000000
v_mov_b32_e32 v0, lds_direct
v_cvt_f32_i32_e32 v0, s0
v_cvt_f64_f32_e32 v[0:1], v2
v_cvt_f32_f64_e32 v0, v[2:3]
v_rcp_f64_e32 v[0:1], 0.5
v_sqrt_f64_e32 v[0:1], 0x40080000
v_rcp_f16_e32 v0, 0x3c00
v_readfirstlane_b32 s0, v1
v_nop
v_clrexcp
v_movreld_b32_e32 v0, v1
v_swap_b32 v0, v1
v_cvt_f16_f32_e32 v0, 0.15915494
// VOPC
v_cmp_lt_f32_e32 vcc_lo, 0.5, v3
v_cmp_eq_u32_e32 vcc_lo, 0x100, v1
v_cmpx_gt_i32_e32 0, v1
v_cmp_class_f32_e32 vcc_lo, v0, v1
v_cmp_eq_f64_e32 vcc_lo, 1.0, v[2:3]
v_cmp_ne_u64_e32 vcc_lo, 0x12345678, v[2:3]
v_cmp_lt_f16_e32 vcc_lo, 0x3800, v1
// VOP3: abs, neg, clamp, omod and op_sel.
v_add_f32_e64 v0, -v1, |v2| clamp
v_add_f32_e64 v0, -|v1|, s2 mul:4
v_add_f32_e64 v0, v1, v2 div:2
v_mul_f32_e64 v0, neg(1.0), v1
v_mul_f32_e64 v0, |-2.0|, v1
v_fma_f32 v0, v1, v2, v3 mul:2
v_fma_f32 v0, -v1, -v2, -v3
v_fma_f32 v0, v1, s2, 0.5
v_fma_f32 v0, v1, 0x40490fdb, v3
v_fma_f64 v[0:1], v[2:3], s[4:5], 1.0
v_fma_f64 v[0:1], v[2:3], 0x40080000, v[4:5]
v_add_co_u32 v0, s4, v1, v2
v_add_co_ci_u32_e64 v0, s1, v1, v2, s3
v_div_scale_f32 v0, vcc_lo, v1, v2, v3
v_mad_u64_u32 v[0:1], null, v2, v3, v[4:5]
v_cmp_lt_f32_e64 s0, v1, v2
v_cmp_lt_f32_e64 s0, -v1, |v2|
v_cmpx_eq_u32_e64 v1, 5
v_cndmask_b32_e64 v0, v1, v2, s4
v_mov_b32_e64 v0, v1
v_sin_f32_e64 v0, -v1 clamp
v_max3_f16 v0, v1, v2, v3 op_sel:[1,0,1,0]
v_med3_f16 v0, -v1, |v2|, 0.5 op_sel:[0,1,0,1] clamp
v_fma_f16 v0, v1, v2, v3 op_sel:[1,1,0,1]
v_mad_u16 v0, v1, v2, v3 op_sel:[0,0,1,0]
v_add_nc_u16 v0, v1, v2 op_sel:[1,1,1]
v_lshlrev_b64 v[0:1], 3, v[2:3]
v_ldexp_f32 v0, v1, v2
v_bfe_u32 v0, v1, 8, 8
v_perm_b32 v0, v1, v2, 0x5040100
v_readlane_b32 s0, v1, 2
v_writelane_b32 v0, s1, m0
v_interp_p1_f32_e64 v0, v1, attr0.x
v_interp_p2_f32_e64 v0, v1, attr3.w clamp
v_interp_mov_f32_e64 v0, p20, attr1.z
v_interp_p1ll_f16 v0, v1, attr2.y high
v_interp_p2_f16 v0, v1, attr0.x, v2 high clamp
v_add3_u32 v0, v1, 0x100, v2
v_trig_preop_f64 v[0:1], v[2:3], 4
// VOP3P
v_pk_add_f16 v0, v1, v2
v_pk_add_f16 v0, v1, v2 op_sel:[1,0] op_sel_hi:[0,1]
v_pk_mul_f16 v0, v1, v2 neg_lo:[1,0] neg_hi:[0,1]
v_pk_fma_f16 v0, v1, v2, v3 clamp
v_pk_add_u16 v0, v1, 1
v_pk_add_f16 v0, 0x3c00, v1
v_pk_mad_i16 v0, v1, v2, v3 op_sel_hi:[0,0,0]
v_fma_mix_f32 v0, v1, v2, v3 op_sel_hi:[1,1,1]
v_fma_mix_f32 v0, -v1, |v2|, v3
v_fma_mixlo_f16 v0, v1, v2, v3 op_sel:[1,0,0]
v_dot2_f32_f16 v0, v1, v2, v3
v_dot4_i32_i8 v0, v1, v2, v3
// VINTRP
v_interp_p1_f32_e32 v0, v1, attr2.y
v_interp_p2_f32_e32 v0, v1, attr0.w
v_interp_mov_f32_e32 v0, p10, attr31.x
// SDWA
v_mov_b32_sdwa v1, v2 dst_sel:BYTE_1 dst_unused:UNUSED_PAD src0_sel:WORD_1
v_mov_b32_sdwa v1, s2 dst_sel:DWORD dst_unused:UNUSED_PRESERVE src0_sel:BYTE_3
v_add_f32_sdwa v0, -v1, |v2| dst_sel:WORD_0 dst_unused:UNUSED_SEXT src0_sel:WORD_1 src1_sel:BYTE_0
v_add_f32_sdwa v0, v1, v2 clamp mul:2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD
v_add_nc_u32_sdwa v0, sext(v1), v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:WORD_1
v_cmp_eq_f32_sdwa vcc_lo, v1, v2 src0_sel:WORD_1 src1_sel:BYTE_2
v_cmp_lt_i32_sdwa s4, v1, s2 src0_sel:DWORD src1_sel:DWORD
v_cvt_f32_f16_sdwa v0, |v1| dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1
// VOP1 SDWA with clamp, omod and sign extension.
v_mov_b32_sdwa v1, v0 clamp dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD
v_log_f32_sdwa v18, v34 mul:2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD
v_cvt_f32_i32_sdwa v1, sext(v0) clamp div:2 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_2
v_mov_b32_sdwa v1, sext(v0) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD
// DPP16
v_add_f32_dpp v0, v1, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v0, -v1, |v2| row_shl:1 row_mask:0xa bank_mask:0x5 bound_ctrl:0
v_mov_b32_dpp v0, v1 row_shr:15 row_mask:0xf bank_mask:0xf
v_mov_b32_dpp v0, v1 row_ror:7 row_mask:0xf bank_mask:0xf fi:1
v_mov_b32_dpp v0, v1 row_mirror row_mask:0xf bank_mask:0xf
v_mov_b32_dpp v0, v1 row_half_mirror row_mask:0xf bank_mask:0xf
v_mov_b32_dpp v0, v1 row_share:3 row_mask:0xf bank_mask:0xf
v_mov_b32_dpp v0, v1 row_xmask:15 row_mask:0xf bank_mask:0xf
v_cvt_f32_i32_dpp v0, v1 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf
// DPP8
v_add_f32_dpp v0, v1, v2 dpp8:[7,6,5,4,3,2,1,0]
v_mov_b32_dpp v0, v1 dpp8:[0,1,2,3,4,5,6,7] fi:1
v_sub_nc_u32_dpp v0, v1, v2 dpp8:[1,1,1,1,1,1,1,1]
// DS
ds_write_b32 v1, v2
ds_write_b32 v1, v2 offset:65535
ds_write2_b32 v1, v2, v3 offset0:4 offset1:8
ds_read_b32 v0, v1 offset:16
ds_read2_b64 v[0:3], v1 offset0:1 offset1:2
ds_read_b128 v[0:3], v4 gds
ds_add_u32 v1, v2
ds_add_rtn_u32 v0, v1, v2 offset:4
ds_cmpst_b32 v1, v2, v3
ds_swizzle_b32 v0, v1 offset:swizzle(QUAD_PERM,1,0,3,2)
ds_swizzle_b32 v0, v1 offset:swizzle(BITMASK_PERM,"01pi0")
ds_swizzle_b32 v0, v1 offset:swizzle(SWAP,4)
ds_swizzle_b32 v0, v1 offset:swizzle(REVERSE,8)
ds_swizzle_b32 v0, v1 offset:swizzle(BROADCAST,4,1)
ds_permute_b32 v0, v1, v2
ds_gws_init v0 gds
ds_append v0
// MUBUF
buffer_load_dword v1, off, s[4:7], 0
buffer_load_dword v1, v2, s[4:7], 0 offen offset:16 glc
buffer_load_dword v1, v2, s[4:7], s3 idxen
buffer_load_dword v1, v[2:3], s[4:7], 0 idxen offen slc dlc
buffer_load_dwordx4 v[0:3], off, s[8:11], s2 offset:4095
buffer_load_dword v[1:2], off, s[4:7], 0 tfe
buffer_load_dword off, s[4:7], 0 lds
buffer_store_dword v1, off, ttmp[4:7], 1.0
buffer_store_dwordx3 v[0:2], v4, s[8:11], 0 offen
buffer_atomic_add v1, v2, s[4:7], 0 offen glc
buffer_atomic_cmpswap v[0:1], off, s[4:7], 0
buffer_load_format_xyzw v[0:3], v4, s[8:11], 0 idxen
buffer_gl0_inv
buffer_gl1_inv
// MTBUF
tbuffer_load_format_x v0, off, s[4:7], 0
tbuffer_load_format_xy v[0:1], v2, s[4:7], s1 format:[BUF_FMT_32_32_FLOAT] offen offset:8
tbuffer_store_format_xyzw v[0:3], off, s[8:11], 0 format:[BUF_FMT_8_8_8_8_UNORM]
tbuffer_store_format_xy v[1:2], off, s[4:7], s1 format:[BUF_FMT_32_32_FLOAT] offset:4
tbuffer_load_format_x v0, off, s[4:7], 0 format:22 glc slc dlc
// MIMG, including NSA, a16, d16, tfe/lwe and atomics.
image_load v[0:3], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D
image_load v0, v1, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_1D unorm
image_load v[0:1], v[2:4], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_3D glc slc dlc
image_load v[0:1], v[2:3], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D tfe
image_load v[0:1], v2, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D a16 d16
image_load v[0:4], v[5:7], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY tfe lwe
image_store v[0:3], v[4:5], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D
image_store_mip v0, v[1:3], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D
image_sample v[0:3], v[4:5], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
image_sample v0, v[1:3], s[8:15], s[16:19] dmask:0x8 dim:SQ_RSRC_IMG_CUBE
image_sample_c v0, [v1, v5, v9], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D
image_sample_d v[0:1], [v2, v3, v4, v5, v6, v7], s[8:15], s[16:19] dmask:0x3 dim:SQ_RSRC_IMG_2D
image_sample_d_cl v[0:3], [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_3D
image_sample_l v[0:3], [v4, v8], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_1D
image_sample_lz v[0:1], v[2:3], s[8:15], s[16:19] dmask:0x3 dim:SQ_RSRC_IMG_2D r128
image_sample_b v0, v[1:2], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_1D a16
image_gather4 v[0:3], v[4:5], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D
image_gather4 v[0:1], v4, s[8:15], s[16:19] dmask:0x2 dim:SQ_RSRC_IMG_2D a16 d16
image_get_resinfo v[0:3], v4, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D
image_atomic_add v0, v[1:2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D glc
image_atomic_cmpswap v[0:1], v[2:3], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D glc
image_atomic_cmpswap v[0:3], v4, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_1D
image_msaa_load v0, v[4:7], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_MSAA_ARRAY
image_bvh_intersect_ray v[0:3], v[4:14], s[8:11]
image_bvh64_intersect_ray v[0:3], v[4:12], s[8:11] a16
// EXP
exp mrt0 v0, v1, v2, v3
exp mrt0 v0, v1, v2, v3 done vm
exp mrtz v0, off, off, off
exp pos0 v1, v2, v3, v4 done
exp param5 v0, v1, off, off
exp mrt1 v0, v0, v1, v1 compr
exp null off, off, off, off done
exp prim v0, off, off, off
// FLAT, GLOBAL, SCRATCH
flat_load_dword v1, v[2:3]
flat_load_dwordx4 v[0:3], v[4:5] offset:16 glc slc dlc
flat_store_dword v[2:3], v1 offset:2047
flat_atomic_add v1, v[2:3], v4 glc
flat_atomic_add v[2:3], v4
flat_atomic_cmpswap_x2 v[0:1], v[2:3], v[4:7] glc
global_load_dword v1, v[2:3], off offset:-8
global_load_dword v1, v2, s[4:5] offset:2047
global_store_dwordx2 v[0:1], v[2:3], off
global_atomic_add v1, v2, v3, s[4:5] glc
global_load_dword_addtid v1, s[2:3]
global_load_ubyte_d16_hi v1, v[2:3], off
scratch_load_dword v1, v2, off
scratch_load_dword v1, off, s2 offset:-2048
scratch_store_dword off, v2, s3 offset:4
scratch_store_dwordx4 v1, v[2:5], off offset:16 glc
