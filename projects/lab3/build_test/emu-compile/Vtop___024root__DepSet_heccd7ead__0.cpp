// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Design implementation internals
// See Vtop.h for the primary calling header

#include "verilated.h"

#include "Vtop___024root.h"

void Vtop___024root___eval_act(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_act\n"); );
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__0(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__0\n"); );
    // Body
    vlSelf->__Vdly__pe_top__DOT__rst_cnt = vlSelf->pe_top__DOT__rst_cnt;
    vlSelf->__Vdlyvset__pe_top__DOT__mem__v0 = 0U;
    vlSelf->__Vdly__pe_top__DOT__state = vlSelf->pe_top__DOT__state;
    if (vlSelf->pe_top__DOT__mem_w_en) {
        vlSelf->pe_top__DOT____Vlvbound_h2da42aae__0 
            = vlSelf->pe_top__DOT__Y[0U];
        if ((0x4fffU >= (0x7fffU & ((IData)(0x3000U) 
                                    + (vlSelf->pe_top__DOT__mem_addr 
                                       << 1U))))) {
            vlSelf->pe_top__DOT__mem[(0x7fffU & ((IData)(0x3000U) 
                                                 + 
                                                 (vlSelf->pe_top__DOT__mem_addr 
                                                  << 1U)))] 
                = vlSelf->pe_top__DOT____Vlvbound_h2da42aae__0;
        }
        vlSelf->pe_top__DOT____Vlvbound_h2daa9b3c__0 
            = vlSelf->pe_top__DOT__Y[1U];
        if ((0x4fffU >= (0x7fffU & ((IData)(0x3001U) 
                                    + (vlSelf->pe_top__DOT__mem_addr 
                                       << 1U))))) {
            vlSelf->pe_top__DOT__mem[(0x7fffU & ((IData)(0x3001U) 
                                                 + 
                                                 (vlSelf->pe_top__DOT__mem_addr 
                                                  << 1U)))] 
                = vlSelf->pe_top__DOT____Vlvbound_h2daa9b3c__0;
        }
    }
    if (vlSelf->pe_top__DOT__mem_wr_en) {
        vlSelf->pe_top__DOT____Vlvbound_h676f7292__0 
            = vlSelf->pe_top__DOT__data_wr;
        if ((0x4fffU >= (0x7fffU & vlSelf->pe_top__DOT__addr_wr))) {
            vlSelf->__Vdlyvval__pe_top__DOT__mem__v0 
                = vlSelf->pe_top__DOT____Vlvbound_h676f7292__0;
            vlSelf->__Vdlyvset__pe_top__DOT__mem__v0 = 1U;
            vlSelf->__Vdlyvdim0__pe_top__DOT__mem__v0 
                = (0x7fffU & vlSelf->pe_top__DOT__addr_wr);
        }
    }
    vlSelf->pe_top__DOT__data_rd = ((0x4fffU >= (0x7fffU 
                                                 & vlSelf->pe_top__DOT__addr_rd))
                                     ? vlSelf->pe_top__DOT__mem
                                    [(0x7fffU & vlSelf->pe_top__DOT__addr_rd)]
                                     : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__0);
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__1(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__1\n"); );
    // Body
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v0 = 
        vlSelf->pe_top__DOT__mem[0x1000U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v0 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v0 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v1 = 
        vlSelf->pe_top__DOT__mem[0x1001U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v1 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v1 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v2 = 
        vlSelf->pe_top__DOT__mem[0x1002U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v2 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v2 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v3 = 
        vlSelf->pe_top__DOT__mem[0x1003U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v3 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v3 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v4 = 
        vlSelf->pe_top__DOT__mem[0x1004U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v4 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v4 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v5 = 
        vlSelf->pe_top__DOT__mem[0x1005U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v5 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v5 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v6 = 
        vlSelf->pe_top__DOT__mem[0x1006U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v6 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v6 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v7 = 
        vlSelf->pe_top__DOT__mem[0x1007U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v7 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v7 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v0 = 
        vlSelf->pe_top__DOT__mem[0x2000U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v0 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v0 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v1 = 
        vlSelf->pe_top__DOT__mem[0x2001U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v1 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v1 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v2 = 
        vlSelf->pe_top__DOT__mem[0x2002U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v2 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v2 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v3 = 
        vlSelf->pe_top__DOT__mem[0x2003U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v3 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v3 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v4 = 
        vlSelf->pe_top__DOT__mem[0x2004U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v4 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v4 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v5 = 
        vlSelf->pe_top__DOT__mem[0x2005U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v5 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v5 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v6 = 
        vlSelf->pe_top__DOT__mem[0x2006U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v6 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v6 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v7 = 
        vlSelf->pe_top__DOT__mem[0x2007U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v7 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v7 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v8 = 
        vlSelf->pe_top__DOT__mem[0x2008U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v8 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v8 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v9 = 
        vlSelf->pe_top__DOT__mem[0x2009U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v9 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v9 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v10 
        = vlSelf->pe_top__DOT__mem[0x200aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v10 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v10 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v11 
        = vlSelf->pe_top__DOT__mem[0x200bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v11 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v11 = 0x40U;
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__2(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__2\n"); );
    // Init
    IData/*31:0*/ __Vdly__pe_top__DOT__X_count;
    __Vdly__pe_top__DOT__X_count = 0;
    // Body
    __Vdly__pe_top__DOT__X_count = vlSelf->pe_top__DOT__X_count;
    if (vlSelf->pe_top__DOT__rst_systolic) {
        __Vdly__pe_top__DOT__X_count = ((IData)(1U) 
                                        + vlSelf->pe_top__DOT__X_count);
        if ((4U > vlSelf->pe_top__DOT__X_count)) {
            vlSelf->pe_top__DOT__X[0U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0U];
            vlSelf->pe_top__DOT__X[1U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][1U];
            vlSelf->pe_top__DOT__X[2U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][2U];
            vlSelf->pe_top__DOT__X[3U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][3U];
            vlSelf->pe_top__DOT__X[4U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][4U];
            vlSelf->pe_top__DOT__X[5U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][5U];
            vlSelf->pe_top__DOT__X[6U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][6U];
            vlSelf->pe_top__DOT__X[7U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][7U];
            vlSelf->pe_top__DOT__X[8U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][8U];
            vlSelf->pe_top__DOT__X[9U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][9U];
            vlSelf->pe_top__DOT__X[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0xaU];
            vlSelf->pe_top__DOT__X[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0xbU];
            vlSelf->pe_top__DOT__X[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0xcU];
            vlSelf->pe_top__DOT__X[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0xdU];
            vlSelf->pe_top__DOT__X[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0xeU];
            vlSelf->pe_top__DOT__X[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0xfU];
            vlSelf->pe_top__DOT__X[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0x10U];
            vlSelf->pe_top__DOT__X[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0x11U];
            vlSelf->pe_top__DOT__X[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0x12U];
            vlSelf->pe_top__DOT__X[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0x13U];
            vlSelf->pe_top__DOT__X[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0x14U];
            vlSelf->pe_top__DOT__X[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0x15U];
            vlSelf->pe_top__DOT__X[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0x16U];
            vlSelf->pe_top__DOT__X[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0x17U];
            vlSelf->pe_top__DOT__W[0U] = vlSelf->pe_top__DOT__W_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][0U];
            vlSelf->pe_top__DOT__W[1U] = vlSelf->pe_top__DOT__W_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][1U];
            vlSelf->pe_top__DOT__W[2U] = vlSelf->pe_top__DOT__W_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][2U];
            vlSelf->pe_top__DOT__W[3U] = vlSelf->pe_top__DOT__W_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][3U];
            vlSelf->pe_top__DOT__W[4U] = vlSelf->pe_top__DOT__W_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][4U];
            vlSelf->pe_top__DOT__W[5U] = vlSelf->pe_top__DOT__W_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][5U];
            vlSelf->pe_top__DOT__W[6U] = vlSelf->pe_top__DOT__W_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][6U];
            vlSelf->pe_top__DOT__W[7U] = vlSelf->pe_top__DOT__W_buffer
                [(3U & vlSelf->pe_top__DOT__X_count)][7U];
        } else if ((7U > vlSelf->pe_top__DOT__X_count)) {
            vlSelf->pe_top__DOT__X[0U] = 0U;
            vlSelf->pe_top__DOT__X[1U] = 0U;
            vlSelf->pe_top__DOT__X[2U] = 0U;
            vlSelf->pe_top__DOT__X[3U] = 0U;
            vlSelf->pe_top__DOT__X[4U] = 0U;
            vlSelf->pe_top__DOT__X[5U] = 0U;
            vlSelf->pe_top__DOT__X[6U] = 0U;
            vlSelf->pe_top__DOT__X[7U] = 0U;
            vlSelf->pe_top__DOT__X[8U] = 0U;
            vlSelf->pe_top__DOT__X[9U] = 0U;
            vlSelf->pe_top__DOT__X[0xaU] = 0U;
            vlSelf->pe_top__DOT__X[0xbU] = 0U;
            vlSelf->pe_top__DOT__X[0xcU] = 0U;
            vlSelf->pe_top__DOT__X[0xdU] = 0U;
            vlSelf->pe_top__DOT__X[0xeU] = 0U;
            vlSelf->pe_top__DOT__X[0xfU] = 0U;
            vlSelf->pe_top__DOT__X[0x10U] = 0U;
            vlSelf->pe_top__DOT__X[0x11U] = 0U;
            vlSelf->pe_top__DOT__X[0x12U] = 0U;
            vlSelf->pe_top__DOT__X[0x13U] = 0U;
            vlSelf->pe_top__DOT__X[0x14U] = 0U;
            vlSelf->pe_top__DOT__X[0x15U] = 0U;
            vlSelf->pe_top__DOT__X[0x16U] = 0U;
            vlSelf->pe_top__DOT__X[0x17U] = 0U;
            vlSelf->pe_top__DOT__W[0U] = 0U;
            vlSelf->pe_top__DOT__W[1U] = 0U;
            vlSelf->pe_top__DOT__W[2U] = 0U;
            vlSelf->pe_top__DOT__W[3U] = 0U;
            vlSelf->pe_top__DOT__W[4U] = 0U;
            vlSelf->pe_top__DOT__W[5U] = 0U;
            vlSelf->pe_top__DOT__W[6U] = 0U;
            vlSelf->pe_top__DOT__W[7U] = 0U;
        }
    } else {
        vlSelf->pe_top__DOT__X[0U] = 0U;
        vlSelf->pe_top__DOT__X[1U] = 0U;
        vlSelf->pe_top__DOT__X[2U] = 0U;
        vlSelf->pe_top__DOT__X[3U] = 0U;
        vlSelf->pe_top__DOT__X[4U] = 0U;
        vlSelf->pe_top__DOT__X[5U] = 0U;
        vlSelf->pe_top__DOT__X[6U] = 0U;
        vlSelf->pe_top__DOT__X[7U] = 0U;
        vlSelf->pe_top__DOT__X[8U] = 0U;
        vlSelf->pe_top__DOT__X[9U] = 0U;
        vlSelf->pe_top__DOT__X[0xaU] = 0U;
        vlSelf->pe_top__DOT__X[0xbU] = 0U;
        vlSelf->pe_top__DOT__X[0xcU] = 0U;
        vlSelf->pe_top__DOT__X[0xdU] = 0U;
        vlSelf->pe_top__DOT__X[0xeU] = 0U;
        vlSelf->pe_top__DOT__X[0xfU] = 0U;
        vlSelf->pe_top__DOT__X[0x10U] = 0U;
        vlSelf->pe_top__DOT__X[0x11U] = 0U;
        vlSelf->pe_top__DOT__X[0x12U] = 0U;
        vlSelf->pe_top__DOT__X[0x13U] = 0U;
        vlSelf->pe_top__DOT__X[0x14U] = 0U;
        vlSelf->pe_top__DOT__X[0x15U] = 0U;
        vlSelf->pe_top__DOT__X[0x16U] = 0U;
        vlSelf->pe_top__DOT__X[0x17U] = 0U;
        vlSelf->pe_top__DOT__W[0U] = 0U;
        vlSelf->pe_top__DOT__W[1U] = 0U;
        vlSelf->pe_top__DOT__W[2U] = 0U;
        vlSelf->pe_top__DOT__W[3U] = 0U;
        vlSelf->pe_top__DOT__W[4U] = 0U;
        vlSelf->pe_top__DOT__W[5U] = 0U;
        vlSelf->pe_top__DOT__W[6U] = 0U;
        vlSelf->pe_top__DOT__W[7U] = 0U;
        __Vdly__pe_top__DOT__X_count = 0U;
    }
    vlSelf->pe_top__DOT__X_count = __Vdly__pe_top__DOT__X_count;
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__3(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__3\n"); );
    // Body
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v0) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v0), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v0);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v1) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v1), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v1);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v2) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v2), 
                        vlSelf->pe_top__DOT__W_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v2);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v3) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v3), 
                        vlSelf->pe_top__DOT__W_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v3);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v4) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v4), 
                        vlSelf->pe_top__DOT__W_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v4);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v5) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v5), 
                        vlSelf->pe_top__DOT__W_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v5);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v6) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v6), 
                        vlSelf->pe_top__DOT__W_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v6);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v7) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v7), 
                        vlSelf->pe_top__DOT__W_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v7);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v0) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v0), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v0);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v1) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v1), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v1);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v2) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v2), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v2);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v3) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v3), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v3);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v4) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v4), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v4);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v5) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v5), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v5);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v6) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v6), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v6);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v7) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v7), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v7);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v8) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v8), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v8);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v9) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v9), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v9);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v10) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v10), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v10);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v11) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v11), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v11);
    }
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__4(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__4\n"); );
    // Init
    VlWide<5>/*159:0*/ __Vtemp_h4d31bc9d__0;
    // Body
    if (VL_UNLIKELY((0U == (IData)(vlSelf->pe_top__DOT__state)))) {
        __Vtemp_h4d31bc9d__0[0U] = 0x2e747874U;
        __Vtemp_h4d31bc9d__0[1U] = 0x5f6f7574U;
        __Vtemp_h4d31bc9d__0[2U] = 0x2f6d656dU;
        __Vtemp_h4d31bc9d__0[3U] = 0x2f6d656dU;
        __Vtemp_h4d31bc9d__0[4U] = 0x2e2eU;
        VL_WRITEMEM_N(true, 32, 20480, 0, VL_CVT_PACK_STR_NW(5, __Vtemp_h4d31bc9d__0)
                      ,  &(vlSelf->pe_top__DOT__mem)
                      , 0, ~0ULL);
        vlSelf->pe_top__DOT__rst_im2col = 0U;
        vlSelf->pe_top__DOT__rst_systolic = 0U;
        vlSelf->__Vdly__pe_top__DOT__state = ((IData)(vlSelf->pe_top__DOT__rst_n)
                                               ? 1U
                                               : 0U);
    } else if ((1U == (IData)(vlSelf->pe_top__DOT__state))) {
        vlSelf->pe_top__DOT__rst_im2col = 1U;
        vlSelf->pe_top__DOT__rst_systolic = 0U;
        vlSelf->__Vdly__pe_top__DOT__state = ((IData)(vlSelf->pe_top__DOT__im2col_done)
                                               ? 2U
                                               : 1U);
    } else if ((2U == (IData)(vlSelf->pe_top__DOT__state))) {
        vlSelf->pe_top__DOT__rst_im2col = 0U;
        vlSelf->pe_top__DOT__rst_systolic = 1U;
        vlSelf->__Vdly__pe_top__DOT__state = ((IData)(vlSelf->pe_top__DOT__systolic_done)
                                               ? 0U
                                               : 2U);
    }
    vlSelf->pe_top__DOT__state = vlSelf->__Vdly__pe_top__DOT__state;
    if (vlSelf->__Vdlyvset__pe_top__DOT__mem__v0) {
        vlSelf->pe_top__DOT__mem[vlSelf->__Vdlyvdim0__pe_top__DOT__mem__v0] 
            = vlSelf->__Vdlyvval__pe_top__DOT__mem__v0;
    }
    if ((0U == (IData)(vlSelf->pe_top__DOT__rst_cnt))) {
        vlSelf->pe_top__DOT__rst_n = 0U;
        vlSelf->__Vdly__pe_top__DOT__rst_cnt = 0U;
    } else {
        if ((1U == (IData)(vlSelf->pe_top__DOT__rst_cnt))) {
            vlSelf->pe_top__DOT__rst_n = 1U;
        }
        if ((2U == (IData)(vlSelf->pe_top__DOT__rst_cnt))) {
            vlSelf->pe_top__DOT__rst_n = 0U;
        }
        vlSelf->__Vdly__pe_top__DOT__rst_cnt = (3U 
                                                & ((IData)(vlSelf->pe_top__DOT__rst_cnt) 
                                                   - (IData)(1U)));
    }
    vlSelf->pe_top__DOT__rst_cnt = vlSelf->__Vdly__pe_top__DOT__rst_cnt;
}

void Vtop___024root___eval_nba(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_nba\n"); );
    // Body
    if (vlSelf->__VnbaTriggered.at(0U)) {
        Vtop___024root___nba_sequent__TOP__0(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(1U)) {
        Vtop___024root___nba_sequent__TOP__1(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(2U)) {
        Vtop___024root___nba_sequent__TOP__2(vlSelf);
        vlSelf->__Vm_traceActivity[1U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(1U)) {
        Vtop___024root___nba_sequent__TOP__3(vlSelf);
        vlSelf->__Vm_traceActivity[2U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(0U)) {
        Vtop___024root___nba_sequent__TOP__4(vlSelf);
        vlSelf->__Vm_traceActivity[3U] = 1U;
    }
}

void Vtop___024root___eval_triggers__act(Vtop___024root* vlSelf);
#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__act(Vtop___024root* vlSelf);
#endif  // VL_DEBUG
#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__nba(Vtop___024root* vlSelf);
#endif  // VL_DEBUG

void Vtop___024root___eval(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval\n"); );
    // Init
    VlTriggerVec<3> __VpreTriggered;
    IData/*31:0*/ __VnbaIterCount;
    CData/*0:0*/ __VnbaContinue;
    // Body
    __VnbaIterCount = 0U;
    __VnbaContinue = 1U;
    while (__VnbaContinue) {
        __VnbaContinue = 0U;
        vlSelf->__VnbaTriggered.clear();
        vlSelf->__VactIterCount = 0U;
        vlSelf->__VactContinue = 1U;
        while (vlSelf->__VactContinue) {
            vlSelf->__VactContinue = 0U;
            Vtop___024root___eval_triggers__act(vlSelf);
            if (vlSelf->__VactTriggered.any()) {
                vlSelf->__VactContinue = 1U;
                if (VL_UNLIKELY((0x64U < vlSelf->__VactIterCount))) {
#ifdef VL_DEBUG
                    Vtop___024root___dump_triggers__act(vlSelf);
#endif
                    VL_FATAL_MT("vsrc/sim/top.v", 15, "", "Active region did not converge.");
                }
                vlSelf->__VactIterCount = ((IData)(1U) 
                                           + vlSelf->__VactIterCount);
                __VpreTriggered.andNot(vlSelf->__VactTriggered, vlSelf->__VnbaTriggered);
                vlSelf->__VnbaTriggered.set(vlSelf->__VactTriggered);
                Vtop___024root___eval_act(vlSelf);
            }
        }
        if (vlSelf->__VnbaTriggered.any()) {
            __VnbaContinue = 1U;
            if (VL_UNLIKELY((0x64U < __VnbaIterCount))) {
#ifdef VL_DEBUG
                Vtop___024root___dump_triggers__nba(vlSelf);
#endif
                VL_FATAL_MT("vsrc/sim/top.v", 15, "", "NBA region did not converge.");
            }
            __VnbaIterCount = ((IData)(1U) + __VnbaIterCount);
            Vtop___024root___eval_nba(vlSelf);
        }
    }
}

#ifdef VL_DEBUG
void Vtop___024root___eval_debug_assertions(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_debug_assertions\n"); );
    // Body
    if (VL_UNLIKELY((vlSelf->clk & 0xfeU))) {
        Verilated::overWidthError("clk");}
}
#endif  // VL_DEBUG
