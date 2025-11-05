// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Design implementation internals
// See Vtop.h for the primary calling header

#include "verilated.h"

#include "Vtop___024root.h"

VL_ATTR_COLD void Vtop___024root___eval_static(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_static\n"); );
}

VL_ATTR_COLD void Vtop___024root___eval_initial__TOP(Vtop___024root* vlSelf);

VL_ATTR_COLD void Vtop___024root___eval_initial(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_initial\n"); );
    // Body
    Vtop___024root___eval_initial__TOP(vlSelf);
    vlSelf->__Vm_traceActivity[3U] = 1U;
    vlSelf->__Vm_traceActivity[2U] = 1U;
    vlSelf->__Vm_traceActivity[1U] = 1U;
    vlSelf->__Vm_traceActivity[0U] = 1U;
    vlSelf->__Vtrigrprev__TOP__clk = vlSelf->clk;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__im2col_done = 1U;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_systolic 
        = vlSelf->pe_top__DOT__rst_systolic;
}

VL_ATTR_COLD void Vtop___024root___eval_initial__TOP(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_initial__TOP\n"); );
    // Init
    VlWide<5>/*159:0*/ __Vtemp_h52ce9f5c__0;
    // Body
    vlSelf->pe_top__DOT____Vxrand_h9b47bc05__0 = VL_RAND_RESET_I(32);
    __Vtemp_h52ce9f5c__0[0U] = 0x2e747874U;
    __Vtemp_h52ce9f5c__0[1U] = 0x696e6974U;
    __Vtemp_h52ce9f5c__0[2U] = 0x6d656d5fU;
    __Vtemp_h52ce9f5c__0[3U] = 0x6d656d2fU;
    __Vtemp_h52ce9f5c__0[4U] = 0x2e2e2fU;
    VL_READMEM_N(true, 32, 20480, 0, VL_CVT_PACK_STR_NW(5, __Vtemp_h52ce9f5c__0)
                 ,  &(vlSelf->pe_top__DOT__mem), 0, ~0ULL);
    vlSelf->pe_top__DOT__state = 0U;
    vlSelf->pe_top__DOT__rst_cnt = 3U;
    vlSelf->pe_top__DOT__im2col_done = 1U;
}

VL_ATTR_COLD void Vtop___024root___eval_final(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_final\n"); );
}

VL_ATTR_COLD void Vtop___024root___eval_settle(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_settle\n"); );
}

#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__act(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___dump_triggers__act\n"); );
    // Body
    if ((1U & (~ (IData)(vlSelf->__VactTriggered.any())))) {
        VL_DBG_MSGF("         No triggers active\n");
    }
    if (vlSelf->__VactTriggered.at(0U)) {
        VL_DBG_MSGF("         'act' region trigger index 0 is active: @(posedge clk)\n");
    }
    if (vlSelf->__VactTriggered.at(1U)) {
        VL_DBG_MSGF("         'act' region trigger index 1 is active: @(posedge pe_top.im2col_done)\n");
    }
    if (vlSelf->__VactTriggered.at(2U)) {
        VL_DBG_MSGF("         'act' region trigger index 2 is active: @(posedge clk or negedge pe_top.rst_systolic)\n");
    }
}
#endif  // VL_DEBUG

#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__nba(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___dump_triggers__nba\n"); );
    // Body
    if ((1U & (~ (IData)(vlSelf->__VnbaTriggered.any())))) {
        VL_DBG_MSGF("         No triggers active\n");
    }
    if (vlSelf->__VnbaTriggered.at(0U)) {
        VL_DBG_MSGF("         'nba' region trigger index 0 is active: @(posedge clk)\n");
    }
    if (vlSelf->__VnbaTriggered.at(1U)) {
        VL_DBG_MSGF("         'nba' region trigger index 1 is active: @(posedge pe_top.im2col_done)\n");
    }
    if (vlSelf->__VnbaTriggered.at(2U)) {
        VL_DBG_MSGF("         'nba' region trigger index 2 is active: @(posedge clk or negedge pe_top.rst_systolic)\n");
    }
}
#endif  // VL_DEBUG

VL_ATTR_COLD void Vtop___024root___ctor_var_reset(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___ctor_var_reset\n"); );
    // Body
    vlSelf->clk = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT____Vxrand_h9b47bc05__0 = VL_RAND_RESET_I(32);
    VL_RAND_RESET_W(768, vlSelf->pe_top__DOT__X);
    VL_RAND_RESET_W(256, vlSelf->pe_top__DOT__W);
    VL_RAND_RESET_W(256, vlSelf->pe_top__DOT__Y);
    vlSelf->pe_top__DOT__mem_w_en = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__mem_addr = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 4; ++__Vi0) {
        VL_RAND_RESET_W(768, vlSelf->pe_top__DOT__X_buffer[__Vi0]);
    }
    for (int __Vi0 = 0; __Vi0 < 4; ++__Vi0) {
        VL_RAND_RESET_W(256, vlSelf->pe_top__DOT__W_buffer[__Vi0]);
    }
    vlSelf->pe_top__DOT__addr_rd = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__addr_wr = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 20480; ++__Vi0) {
        vlSelf->pe_top__DOT__mem[__Vi0] = VL_RAND_RESET_I(32);
    }
    vlSelf->pe_top__DOT__data_rd = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__data_wr = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__mem_wr_en = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__rst_im2col = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__rst_systolic = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col_done = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__systolic_done = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__state = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__rst_n = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__rst_cnt = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__X_count = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT____Vlvbound_h676f7292__0 = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT____Vlvbound_h2da42aae__0 = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT____Vlvbound_h2daa9b3c__0 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvdim0__pe_top__DOT__mem__v0 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__mem__v0 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__mem__v0 = 0;
    vlSelf->__Vdly__pe_top__DOT__state = VL_RAND_RESET_I(2);
    vlSelf->__Vdly__pe_top__DOT__rst_cnt = VL_RAND_RESET_I(2);
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v0 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v0 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v0 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v1 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v1 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v1 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v2 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v2 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v2 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v3 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v3 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v3 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v4 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v4 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v4 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v5 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v5 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v5 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v6 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v6 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v6 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v7 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v7 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v7 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v0 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v0 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v0 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v1 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v1 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v1 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v2 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v2 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v2 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v3 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v3 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v3 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v4 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v4 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v4 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v5 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v5 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v5 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v6 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v6 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v6 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v7 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v7 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v7 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v8 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v8 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v8 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v9 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v9 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v9 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v10 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v10 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v10 = 0;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v11 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v11 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v11 = 0;
    vlSelf->__Vtrigrprev__TOP__clk = VL_RAND_RESET_I(1);
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__im2col_done = VL_RAND_RESET_I(1);
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_systolic = VL_RAND_RESET_I(1);
    for (int __Vi0 = 0; __Vi0 < 4; ++__Vi0) {
        vlSelf->__Vm_traceActivity[__Vi0] = 0;
    }
}
