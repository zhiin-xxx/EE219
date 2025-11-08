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
    vlSelf->__Vm_traceActivity[4U] = 1U;
    vlSelf->__Vm_traceActivity[3U] = 1U;
    vlSelf->__Vm_traceActivity[2U] = 1U;
    vlSelf->__Vm_traceActivity[1U] = 1U;
    vlSelf->__Vm_traceActivity[0U] = 1U;
    vlSelf->__Vtrigrprev__TOP__clk = vlSelf->clk;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__im2col_done 
        = vlSelf->pe_top__DOT__im2col_done;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_systolic 
        = vlSelf->pe_top__DOT__rst_systolic;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_im2col 
        = vlSelf->pe_top__DOT__rst_im2col;
}

VL_ATTR_COLD void Vtop___024root___eval_initial__TOP(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_initial__TOP\n"); );
    // Init
    VlWide<8>/*255:0*/ __Vtemp_h34d53dfc__0;
    VlWide<24>/*767:0*/ __Vtemp_h34d6b87c__0;
    VlWide<8>/*255:0*/ __Vtemp_h34d53dfc__1;
    VlWide<24>/*767:0*/ __Vtemp_h34d6b87c__1;
    VlWide<5>/*159:0*/ __Vtemp_h52ce9f5c__0;
    // Body
    VL_RAND_RESET_W(256, __Vtemp_h34d53dfc__0);
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[0U] 
        = __Vtemp_h34d53dfc__0[0U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[1U] 
        = __Vtemp_h34d53dfc__0[1U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[2U] 
        = __Vtemp_h34d53dfc__0[2U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[3U] 
        = __Vtemp_h34d53dfc__0[3U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[4U] 
        = __Vtemp_h34d53dfc__0[4U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[5U] 
        = __Vtemp_h34d53dfc__0[5U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[6U] 
        = __Vtemp_h34d53dfc__0[6U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[7U] 
        = __Vtemp_h34d53dfc__0[7U];
    VL_RAND_RESET_W(768, __Vtemp_h34d6b87c__0);
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0U] 
        = __Vtemp_h34d6b87c__0[0U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[1U] 
        = __Vtemp_h34d6b87c__0[1U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[2U] 
        = __Vtemp_h34d6b87c__0[2U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[3U] 
        = __Vtemp_h34d6b87c__0[3U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[4U] 
        = __Vtemp_h34d6b87c__0[4U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[5U] 
        = __Vtemp_h34d6b87c__0[5U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[6U] 
        = __Vtemp_h34d6b87c__0[6U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[7U] 
        = __Vtemp_h34d6b87c__0[7U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[8U] 
        = __Vtemp_h34d6b87c__0[8U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[9U] 
        = __Vtemp_h34d6b87c__0[9U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xaU] 
        = __Vtemp_h34d6b87c__0[0xaU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xbU] 
        = __Vtemp_h34d6b87c__0[0xbU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xcU] 
        = __Vtemp_h34d6b87c__0[0xcU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xdU] 
        = __Vtemp_h34d6b87c__0[0xdU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xeU] 
        = __Vtemp_h34d6b87c__0[0xeU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xfU] 
        = __Vtemp_h34d6b87c__0[0xfU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x10U] 
        = __Vtemp_h34d6b87c__0[0x10U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x11U] 
        = __Vtemp_h34d6b87c__0[0x11U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x12U] 
        = __Vtemp_h34d6b87c__0[0x12U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x13U] 
        = __Vtemp_h34d6b87c__0[0x13U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x14U] 
        = __Vtemp_h34d6b87c__0[0x14U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x15U] 
        = __Vtemp_h34d6b87c__0[0x15U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x16U] 
        = __Vtemp_h34d6b87c__0[0x16U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x17U] 
        = __Vtemp_h34d6b87c__0[0x17U];
    VL_RAND_RESET_W(256, __Vtemp_h34d53dfc__1);
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[0U] 
        = __Vtemp_h34d53dfc__1[0U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[1U] 
        = __Vtemp_h34d53dfc__1[1U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[2U] 
        = __Vtemp_h34d53dfc__1[2U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[3U] 
        = __Vtemp_h34d53dfc__1[3U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[4U] 
        = __Vtemp_h34d53dfc__1[4U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[5U] 
        = __Vtemp_h34d53dfc__1[5U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[6U] 
        = __Vtemp_h34d53dfc__1[6U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[7U] 
        = __Vtemp_h34d53dfc__1[7U];
    VL_RAND_RESET_W(768, __Vtemp_h34d6b87c__1);
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0U] 
        = __Vtemp_h34d6b87c__1[0U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[1U] 
        = __Vtemp_h34d6b87c__1[1U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[2U] 
        = __Vtemp_h34d6b87c__1[2U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[3U] 
        = __Vtemp_h34d6b87c__1[3U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[4U] 
        = __Vtemp_h34d6b87c__1[4U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[5U] 
        = __Vtemp_h34d6b87c__1[5U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[6U] 
        = __Vtemp_h34d6b87c__1[6U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[7U] 
        = __Vtemp_h34d6b87c__1[7U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[8U] 
        = __Vtemp_h34d6b87c__1[8U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[9U] 
        = __Vtemp_h34d6b87c__1[9U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xaU] 
        = __Vtemp_h34d6b87c__1[0xaU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xbU] 
        = __Vtemp_h34d6b87c__1[0xbU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xcU] 
        = __Vtemp_h34d6b87c__1[0xcU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xdU] 
        = __Vtemp_h34d6b87c__1[0xdU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xeU] 
        = __Vtemp_h34d6b87c__1[0xeU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xfU] 
        = __Vtemp_h34d6b87c__1[0xfU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x10U] 
        = __Vtemp_h34d6b87c__1[0x10U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x11U] 
        = __Vtemp_h34d6b87c__1[0x11U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x12U] 
        = __Vtemp_h34d6b87c__1[0x12U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x13U] 
        = __Vtemp_h34d6b87c__1[0x13U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x14U] 
        = __Vtemp_h34d6b87c__1[0x14U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x15U] 
        = __Vtemp_h34d6b87c__1[0x15U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x16U] 
        = __Vtemp_h34d6b87c__1[0x16U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x17U] 
        = __Vtemp_h34d6b87c__1[0x17U];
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
    if (vlSelf->__VactTriggered.at(3U)) {
        VL_DBG_MSGF("         'act' region trigger index 3 is active: @(posedge clk or negedge pe_top.rst_im2col)\n");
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
    if (vlSelf->__VnbaTriggered.at(3U)) {
        VL_DBG_MSGF("         'nba' region trigger index 3 is active: @(posedge clk or negedge pe_top.rst_im2col)\n");
    }
}
#endif  // VL_DEBUG

VL_ATTR_COLD void Vtop___024root___ctor_var_reset(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___ctor_var_reset\n"); );
    // Body
    vlSelf->clk = VL_RAND_RESET_I(1);
    VL_RAND_RESET_W(256, vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1);
    VL_RAND_RESET_W(768, vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1);
    VL_RAND_RESET_W(256, vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0);
    VL_RAND_RESET_W(768, vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0);
    vlSelf->pe_top__DOT____Vxrand_h9b47bc05__0 = VL_RAND_RESET_I(32);
    VL_RAND_RESET_W(768, vlSelf->pe_top__DOT__X);
    VL_RAND_RESET_W(256, vlSelf->pe_top__DOT__W);
    VL_RAND_RESET_W(256, vlSelf->pe_top__DOT__Y);
    vlSelf->pe_top__DOT__mem_w_en = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__mem_addr = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 18; ++__Vi0) {
        VL_RAND_RESET_W(768, vlSelf->pe_top__DOT__X_buffer[__Vi0]);
    }
    for (int __Vi0 = 0; __Vi0 < 18; ++__Vi0) {
        VL_RAND_RESET_W(256, vlSelf->pe_top__DOT__W_buffer[__Vi0]);
    }
    for (int __Vi0 = 0; __Vi0 < 20480; ++__Vi0) {
        vlSelf->pe_top__DOT__mem[__Vi0] = VL_RAND_RESET_I(32);
    }
    vlSelf->pe_top__DOT__data_rd = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__mem_wr_en = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__rst_im2col = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__rst_systolic = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col_done = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__systolic_done = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__state = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__rst_n = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__rst_cnt = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__pi = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__ph = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__pw = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__pc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__X_count = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__a = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT____Vlvbound_h676f7292__0 = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT____Vlvbound_h2da42aae__0 = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT____Vlvbound_h2daa9b3c__0 = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 1; ++__Vi0) {
        for (int __Vi1 = 0; __Vi1 < 2; ++__Vi1) {
            for (int __Vi2 = 0; __Vi2 < 2; ++__Vi2) {
                for (int __Vi3 = 0; __Vi3 < 2; ++__Vi3) {
                    vlSelf->pe_top__DOT__im2col__DOT__feature_map[__Vi0][__Vi1][__Vi2][__Vi3] = VL_RAND_RESET_I(32);
                }
            }
        }
    }
    vlSelf->pe_top__DOT__im2col__DOT__n_cnt = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__h_cnt = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__w_cnt = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__c_cnt = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__n_s = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__oh_cnt = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__ow_cnt = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__fh_cnt = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__im2col__DOT__fw_cnt = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__im2col__DOT__ch_cnt = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__fn_w = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__fn_s = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt = VL_RAND_RESET_I(1);
    for (int __Vi0 = 0; __Vi0 < 2; ++__Vi0) {
        for (int __Vi1 = 0; __Vi1 < 3; ++__Vi1) {
            for (int __Vi2 = 0; __Vi2 < 3; ++__Vi2) {
                for (int __Vi3 = 0; __Vi3 < 2; ++__Vi3) {
                    vlSelf->pe_top__DOT__im2col__DOT__weight_map[__Vi0][__Vi1][__Vi2][__Vi3] = VL_RAND_RESET_I(32);
                }
            }
        }
    }
    vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__state = VL_RAND_RESET_I(3);
    vlSelf->pe_top__DOT__im2col__DOT__pi = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__ph = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__pw = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__pc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__write_phase = VL_RAND_RESET_I(2);
    vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_h2ac679e3__0 = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_haae88ade__0 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvdim0__pe_top__DOT__mem__v0 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__mem__v0 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__mem__v0 = 0;
    vlSelf->__Vdly__pe_top__DOT__state = VL_RAND_RESET_I(2);
    vlSelf->__Vdly__pe_top__DOT__rst_cnt = VL_RAND_RESET_I(2);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col_done = VL_RAND_RESET_I(1);
    vlSelf->__Vtrigrprev__TOP__clk = VL_RAND_RESET_I(1);
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__im2col_done = VL_RAND_RESET_I(1);
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_systolic = VL_RAND_RESET_I(1);
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_im2col = VL_RAND_RESET_I(1);
    for (int __Vi0 = 0; __Vi0 < 5; ++__Vi0) {
        vlSelf->__Vm_traceActivity[__Vi0] = 0;
    }
}
