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
    vlSelf->__Vm_traceActivity[5U] = 1U;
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
    VlWide<5>/*159:0*/ __Vtemp_h52ce9f5c__0;
    VlWide<5>/*159:0*/ __Vtemp_h4d31bc9d__0;
    // Body
    VL_RAND_RESET_W(256, __Vtemp_h34d53dfc__0);
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[0U] 
        = __Vtemp_h34d53dfc__0[0U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[1U] 
        = __Vtemp_h34d53dfc__0[1U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[2U] 
        = __Vtemp_h34d53dfc__0[2U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[3U] 
        = __Vtemp_h34d53dfc__0[3U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[4U] 
        = __Vtemp_h34d53dfc__0[4U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[5U] 
        = __Vtemp_h34d53dfc__0[5U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[6U] 
        = __Vtemp_h34d53dfc__0[6U];
    vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[7U] 
        = __Vtemp_h34d53dfc__0[7U];
    VL_RAND_RESET_W(768, __Vtemp_h34d6b87c__0);
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0U] 
        = __Vtemp_h34d6b87c__0[0U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[1U] 
        = __Vtemp_h34d6b87c__0[1U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[2U] 
        = __Vtemp_h34d6b87c__0[2U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[3U] 
        = __Vtemp_h34d6b87c__0[3U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[4U] 
        = __Vtemp_h34d6b87c__0[4U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[5U] 
        = __Vtemp_h34d6b87c__0[5U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[6U] 
        = __Vtemp_h34d6b87c__0[6U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[7U] 
        = __Vtemp_h34d6b87c__0[7U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[8U] 
        = __Vtemp_h34d6b87c__0[8U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[9U] 
        = __Vtemp_h34d6b87c__0[9U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xaU] 
        = __Vtemp_h34d6b87c__0[0xaU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xbU] 
        = __Vtemp_h34d6b87c__0[0xbU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xcU] 
        = __Vtemp_h34d6b87c__0[0xcU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xdU] 
        = __Vtemp_h34d6b87c__0[0xdU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xeU] 
        = __Vtemp_h34d6b87c__0[0xeU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xfU] 
        = __Vtemp_h34d6b87c__0[0xfU];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x10U] 
        = __Vtemp_h34d6b87c__0[0x10U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x11U] 
        = __Vtemp_h34d6b87c__0[0x11U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x12U] 
        = __Vtemp_h34d6b87c__0[0x12U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x13U] 
        = __Vtemp_h34d6b87c__0[0x13U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x14U] 
        = __Vtemp_h34d6b87c__0[0x14U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x15U] 
        = __Vtemp_h34d6b87c__0[0x15U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x16U] 
        = __Vtemp_h34d6b87c__0[0x16U];
    vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x17U] 
        = __Vtemp_h34d6b87c__0[0x17U];
    __Vtemp_h52ce9f5c__0[0U] = 0x2e747874U;
    __Vtemp_h52ce9f5c__0[1U] = 0x696e6974U;
    __Vtemp_h52ce9f5c__0[2U] = 0x6d656d5fU;
    __Vtemp_h52ce9f5c__0[3U] = 0x6d656d2fU;
    __Vtemp_h52ce9f5c__0[4U] = 0x2e2e2fU;
    VL_READMEM_N(true, 32, 65536, 0, VL_CVT_PACK_STR_NW(5, __Vtemp_h52ce9f5c__0)
                 ,  &(vlSelf->pe_top__DOT__mem), 0, ~0ULL);
    vlSelf->pe_top__DOT__state = 0U;
    vlSelf->pe_top__DOT__rst_cnt = 3U;
    __Vtemp_h4d31bc9d__0[0U] = 0x2e747874U;
    __Vtemp_h4d31bc9d__0[1U] = 0x5f6f7574U;
    __Vtemp_h4d31bc9d__0[2U] = 0x2f6d656dU;
    __Vtemp_h4d31bc9d__0[3U] = 0x2f6d656dU;
    __Vtemp_h4d31bc9d__0[4U] = 0x2e2eU;
    vlSelf->pe_top__DOT__fd = VL_FOPEN_NN(VL_CVT_PACK_STR_NW(5, __Vtemp_h4d31bc9d__0)
                                          , std::string{"w"});
    vlSelf->pe_top__DOT__im2col__DOT____Vxrand_h9b47bc05__0 
        = VL_RAND_RESET_I(32);
}

VL_ATTR_COLD void Vtop___024root___eval_final(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_final\n"); );
}

VL_ATTR_COLD void Vtop___024root___eval_triggers__stl(Vtop___024root* vlSelf);
#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__stl(Vtop___024root* vlSelf);
#endif  // VL_DEBUG
VL_ATTR_COLD void Vtop___024root___eval_stl(Vtop___024root* vlSelf);

VL_ATTR_COLD void Vtop___024root___eval_settle(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_settle\n"); );
    // Init
    CData/*0:0*/ __VstlContinue;
    // Body
    vlSelf->__VstlIterCount = 0U;
    __VstlContinue = 1U;
    while (__VstlContinue) {
        __VstlContinue = 0U;
        Vtop___024root___eval_triggers__stl(vlSelf);
        if (vlSelf->__VstlTriggered.any()) {
            __VstlContinue = 1U;
            if (VL_UNLIKELY((0x64U < vlSelf->__VstlIterCount))) {
#ifdef VL_DEBUG
                Vtop___024root___dump_triggers__stl(vlSelf);
#endif
                VL_FATAL_MT("vsrc/sim/top.v", 15, "", "Settle region did not converge.");
            }
            vlSelf->__VstlIterCount = ((IData)(1U) 
                                       + vlSelf->__VstlIterCount);
            Vtop___024root___eval_stl(vlSelf);
        }
    }
}

#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__stl(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___dump_triggers__stl\n"); );
    // Body
    if ((1U & (~ (IData)(vlSelf->__VstlTriggered.any())))) {
        VL_DBG_MSGF("         No triggers active\n");
    }
    if (vlSelf->__VstlTriggered.at(0U)) {
        VL_DBG_MSGF("         'stl' region trigger index 0 is active: Internal 'stl' trigger - first iteration\n");
    }
}
#endif  // VL_DEBUG

void Vtop___024root___nba_comb__TOP__0(Vtop___024root* vlSelf);

VL_ATTR_COLD void Vtop___024root___eval_stl(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_stl\n"); );
    // Body
    if (vlSelf->__VstlTriggered.at(0U)) {
        Vtop___024root___nba_comb__TOP__0(vlSelf);
        vlSelf->__Vm_traceActivity[5U] = 1U;
        vlSelf->__Vm_traceActivity[4U] = 1U;
        vlSelf->__Vm_traceActivity[3U] = 1U;
        vlSelf->__Vm_traceActivity[2U] = 1U;
        vlSelf->__Vm_traceActivity[1U] = 1U;
        vlSelf->__Vm_traceActivity[0U] = 1U;
    }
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
    vlSelf->done = VL_RAND_RESET_I(1);
    VL_RAND_RESET_W(256, vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0);
    VL_RAND_RESET_W(768, vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0);
    VL_RAND_RESET_W(768, vlSelf->pe_top__DOT__X);
    VL_RAND_RESET_W(256, vlSelf->pe_top__DOT__W);
    vlSelf->pe_top__DOT__mem_w_en = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__mem_addr = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 1; ++__Vi0) {
        VL_RAND_RESET_W(768, vlSelf->pe_top__DOT__X_buffer[__Vi0]);
    }
    for (int __Vi0 = 0; __Vi0 < 1; ++__Vi0) {
        VL_RAND_RESET_W(256, vlSelf->pe_top__DOT__W_buffer[__Vi0]);
    }
    vlSelf->pe_top__DOT__m = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 65536; ++__Vi0) {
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
    vlSelf->pe_top__DOT__done_first_row = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__fd = 0;
    vlSelf->pe_top__DOT__X_count = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__a = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__b = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT____Vxrand_h9b47bc05__0 = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 1; ++__Vi0) {
        for (int __Vi1 = 0; __Vi1 < 3; ++__Vi1) {
            for (int __Vi2 = 0; __Vi2 < 4; ++__Vi2) {
                for (int __Vi3 = 0; __Vi3 < 1; ++__Vi3) {
                    vlSelf->pe_top__DOT__im2col__DOT__feature_map[__Vi0][__Vi1][__Vi2][__Vi3] = VL_RAND_RESET_I(32);
                }
            }
        }
    }
    vlSelf->pe_top__DOT__im2col__DOT__n_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__h_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__w_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__c_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__n_s = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__oh_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__ow_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__fh_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__fw_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__ch_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__fn_w = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__fn_s = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 1; ++__Vi0) {
        for (int __Vi1 = 0; __Vi1 < 1; ++__Vi1) {
            for (int __Vi2 = 0; __Vi2 < 1; ++__Vi2) {
                for (int __Vi3 = 0; __Vi3 < 7; ++__Vi3) {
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
    vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_hd8ac9d15__0 = VL_RAND_RESET_I(32);
    VL_RAND_RESET_W(256, vlSelf->pe_top__DOT__systolic_array__DOT__Y_reg);
    for (int __Vi0 = 0; __Vi0 < 24; ++__Vi0) {
        for (int __Vi1 = 0; __Vi1 < 8; ++__Vi1) {
            vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr[__Vi0][__Vi1] = VL_RAND_RESET_I(1);
        }
    }
    for (int __Vi0 = 0; __Vi0 < 24; ++__Vi0) {
        for (int __Vi1 = 0; __Vi1 < 8; ++__Vi1) {
            vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr[__Vi0][__Vi1] = VL_RAND_RESET_I(1);
        }
    }
    for (int __Vi0 = 0; __Vi0 < 24; ++__Vi0) {
        for (int __Vi1 = 0; __Vi1 < 8; ++__Vi1) {
            vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr[__Vi0][__Vi1] = VL_RAND_RESET_I(32);
        }
    }
    for (int __Vi0 = 0; __Vi0 < 24; ++__Vi0) {
        for (int __Vi1 = 0; __Vi1 < 8; ++__Vi1) {
            vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr[__Vi0][__Vi1] = VL_RAND_RESET_I(32);
        }
    }
    for (int __Vi0 = 0; __Vi0 < 24; ++__Vi0) {
        for (int __Vi1 = 0; __Vi1 < 8; ++__Vi1) {
            vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[__Vi0][__Vi1] = VL_RAND_RESET_I(32);
        }
    }
    vlSelf->pe_top__DOT__systolic_array__DOT__write_row_idx = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__write_active = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__systolic_array__DOT__ii = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__jj = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT____Vlvbound_hed9ade44__1 = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__systolic_array__DOT____Vlvbound_hbd714399__1 = VL_RAND_RESET_I(1);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = VL_RAND_RESET_I(32);
    vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvdim0__pe_top__DOT__mem__v0 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__mem__v0 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__mem__v0 = 0;
    vlSelf->__Vdly__pe_top__DOT__rst_im2col = VL_RAND_RESET_I(1);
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
    vlSelf->__Vdly__pe_top__DOT__X_count = VL_RAND_RESET_I(32);
    VL_RAND_RESET_W(768, vlSelf->__Vdly__pe_top__DOT__X);
    VL_RAND_RESET_W(256, vlSelf->__Vdly__pe_top__DOT__W);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v176 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v177 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v178 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v179 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v180 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v181 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v182 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v183 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v184 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v185 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v186 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v187 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v188 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v189 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v190 = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__y_out_arr__v191 = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__systolic_array__DOT__write_active = VL_RAND_RESET_I(1);
    vlSelf->__Vdly__pe_top__DOT__systolic_array__DOT__write_row_idx = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v0 = 0;
    vlSelf->__Vdly__pe_top__DOT__mem_w_en = VL_RAND_RESET_I(1);
    vlSelf->__Vdly__pe_top__DOT__mem_addr = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__systolic_done = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v8 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v9 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v9 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v9 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v10 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v11 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v11 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v11 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v12 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v13 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v13 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v13 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v14 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v15 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v15 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v15 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v16 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v17 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v17 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v17 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v18 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v19 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v19 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v19 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v20 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v21 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v21 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v21 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v22 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v23 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v23 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v23 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v24 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v25 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v25 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v25 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v26 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v27 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v27 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v27 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v28 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v29 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v29 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v29 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v30 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v31 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v31 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v31 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v32 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v33 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v33 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v33 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v34 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v35 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v35 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v35 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v36 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v37 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v37 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v37 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v38 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v39 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v39 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v39 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v40 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v41 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v41 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v41 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v42 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v43 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v43 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v43 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v44 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v45 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v45 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v45 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v46 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v47 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v47 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v47 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v48 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v49 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v49 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v49 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v50 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v51 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v51 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v51 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v52 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v53 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v53 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v53 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v54 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v55 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v55 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v55 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v56 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v57 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v57 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v57 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v58 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v59 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v59 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v59 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v60 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v61 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v61 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v61 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v62 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v63 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v63 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v63 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v64 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v65 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v65 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v65 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v66 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v67 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v67 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v67 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v68 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v69 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v69 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v69 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v70 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v71 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v71 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v71 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v72 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v73 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v73 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v73 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v74 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v75 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v75 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v75 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v76 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v77 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v77 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v77 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v78 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v79 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v79 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v79 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v80 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v81 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v81 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v81 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v82 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v83 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v83 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v83 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v84 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v85 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v85 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v85 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v86 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v87 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v87 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v87 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v88 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v89 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v89 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v89 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v90 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v91 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v91 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v91 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v92 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v93 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v93 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v93 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v94 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v95 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v95 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v95 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v96 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v97 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v97 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v97 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v98 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v99 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v99 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v99 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v100 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v101 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v101 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v101 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v102 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v103 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v103 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v103 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v104 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v105 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v105 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v105 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v106 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v107 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v107 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v107 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v108 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v109 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v109 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v109 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v110 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v111 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v111 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v111 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v112 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v113 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v113 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v113 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v114 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v115 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v115 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v115 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v116 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v117 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v117 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v117 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v118 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v119 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v119 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v119 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v120 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v121 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v121 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v121 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v122 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v123 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v123 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v123 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v124 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v125 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v125 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v125 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v126 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v127 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v127 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v127 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v128 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v129 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v129 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v129 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v130 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v131 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v131 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v131 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v132 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v133 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v133 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v133 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v134 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v135 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v135 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v135 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v136 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v137 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v137 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v137 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v138 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v139 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v139 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v139 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v140 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v141 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v141 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v141 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v142 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v143 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v143 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v143 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v144 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v145 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v145 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v145 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v146 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v147 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v147 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v147 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v148 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v149 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v149 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v149 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v150 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v151 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v151 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v151 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v152 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v153 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v153 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v153 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v154 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v155 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v155 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v155 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v156 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v157 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v157 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v157 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v158 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v159 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v159 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v159 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v160 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v161 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v161 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v161 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v162 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v163 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v163 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v163 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v164 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v165 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v165 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v165 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v166 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v167 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v167 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v167 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v168 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v169 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v169 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v169 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v170 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v171 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v171 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v171 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v172 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v173 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v173 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v173 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v174 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__output_en_arr__v175 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v175 = 0;
    vlSelf->__Vdlyvval__pe_top__DOT__systolic_array__DOT__bypass_arr__v175 = VL_RAND_RESET_I(1);
    vlSelf->__Vdlyvset__pe_top__DOT__systolic_array__DOT__output_en_arr__v176 = 0;
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state = VL_RAND_RESET_I(3);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase = VL_RAND_RESET_I(2);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ow_cnt = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__oh_cnt = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_cnt = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_cnt = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_cnt = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__n_s = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = VL_RAND_RESET_I(32);
    vlSelf->__Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__c_cnt = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__w_cnt = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__h_cnt = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__n_cnt = VL_RAND_RESET_I(32);
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg = VL_RAND_RESET_I(32);
    vlSelf->__Vtrigrprev__TOP__clk = VL_RAND_RESET_I(1);
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__im2col_done = VL_RAND_RESET_I(1);
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_systolic = VL_RAND_RESET_I(1);
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_im2col = VL_RAND_RESET_I(1);
    for (int __Vi0 = 0; __Vi0 < 6; ++__Vi0) {
        vlSelf->__Vm_traceActivity[__Vi0] = 0;
    }
}
