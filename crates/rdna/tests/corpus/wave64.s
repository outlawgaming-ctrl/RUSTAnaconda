// Cross-check corpus for anaconda-rdna (gfx1030, wave64): lane masks are
// SGPR pairs. Written for this project.
v_cmp_lt_f32_e32 vcc, 0.5, v3
v_cmp_eq_u32_e64 s[4:5], v1, 7
v_cmpx_gt_i32_e32 0, v1
v_cndmask_b32_e32 v0, v1, v2, vcc
v_cndmask_b32_e64 v0, v1, v2, s[6:7]
v_add_co_u32 v0, s[4:5], v1, v2
v_add_co_ci_u32_e32 v0, vcc, v1, v2, vcc
v_add_co_ci_u32_e64 v0, s[2:3], v1, v2, s[4:5]
v_sub_co_u32 v0, vcc, v1, 5
v_div_scale_f32 v0, vcc, v1, v2, v3
v_div_fmas_f32 v0, v1, v2, v3
v_mad_u64_u32 v[0:1], s[2:3], v2, v3, v[4:5]
v_cmp_class_f32_sdwa s[4:5], v1, v2 src0_sel:WORD_1 src1_sel:DWORD
v_cmp_eq_f32_sdwa vcc, v1, v2 src0_sel:DWORD src1_sel:DWORD
v_cndmask_b32_dpp v0, v1, v2, vcc quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_co_ci_u32_dpp v0, vcc, v1, v2, vcc dpp8:[7,6,5,4,3,2,1,0]
s_and_saveexec_b64 s[0:1], vcc
s_mov_b64 exec, s[0:1]
s_cbranch_vccnz 3
v_readfirstlane_b32 s0, v1
