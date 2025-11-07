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
    vlSelf->__Vdly__pe_top__DOT__state = vlSelf->pe_top__DOT__state;
    vlSelf->__Vdlyvset__pe_top__DOT__mem__v0 = 0U;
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
            = vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg;
        if ((0x4fffU >= (0x7fffU & vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg))) {
            vlSelf->__Vdlyvval__pe_top__DOT__mem__v0 
                = vlSelf->pe_top__DOT____Vlvbound_h676f7292__0;
            vlSelf->__Vdlyvset__pe_top__DOT__mem__v0 = 1U;
            vlSelf->__Vdlyvdim0__pe_top__DOT__mem__v0 
                = (0x7fffU & vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
        }
    }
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
    VlWide<24>/*767:0*/ __Vtemp_hee3b0d18__0;
    VlWide<24>/*767:0*/ __Vtemp_hee3b0bce__0;
    VlWide<24>/*767:0*/ __Vtemp_hee3b0c96__0;
    VlWide<8>/*255:0*/ __Vtemp_he02f21aa__0;
    VlWide<8>/*255:0*/ __Vtemp_he02f2088__0;
    // Body
    __Vdly__pe_top__DOT__X_count = vlSelf->pe_top__DOT__X_count;
    if (vlSelf->pe_top__DOT__rst_systolic) {
        __Vdly__pe_top__DOT__X_count = ((IData)(1U) 
                                        + vlSelf->pe_top__DOT__X_count);
        if (VL_UNLIKELY((4U > vlSelf->pe_top__DOT__X_count))) {
            VL_WRITEF("Systolic Array Input at time %0t:\n",
                      64,VL_TIME_UNITED_Q(1000),-9);
            vlSelf->pe_top__DOT__a = 2U;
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
            VL_WRITEF("X = ");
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
            __Vtemp_hee3b0d18__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0U];
            __Vtemp_hee3b0d18__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [0U][1U];
            __Vtemp_hee3b0d18__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [0U][2U];
            __Vtemp_hee3b0d18__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [0U][3U];
            __Vtemp_hee3b0d18__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [0U][4U];
            __Vtemp_hee3b0d18__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [0U][5U];
            __Vtemp_hee3b0d18__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [0U][6U];
            __Vtemp_hee3b0d18__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [0U][7U];
            __Vtemp_hee3b0d18__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [0U][8U];
            __Vtemp_hee3b0d18__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [0U][9U];
            __Vtemp_hee3b0d18__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xaU];
            __Vtemp_hee3b0d18__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xbU];
            __Vtemp_hee3b0d18__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xcU];
            __Vtemp_hee3b0d18__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xdU];
            __Vtemp_hee3b0d18__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xeU];
            __Vtemp_hee3b0d18__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xfU];
            __Vtemp_hee3b0d18__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x10U];
            __Vtemp_hee3b0d18__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x11U];
            __Vtemp_hee3b0d18__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x12U];
            __Vtemp_hee3b0d18__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x13U];
            __Vtemp_hee3b0d18__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x14U];
            __Vtemp_hee3b0d18__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x15U];
            __Vtemp_hee3b0d18__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x16U];
            __Vtemp_hee3b0d18__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x17U];
            VL_WRITEF("%08x ",768,__Vtemp_hee3b0d18__0.data());
            __Vtemp_hee3b0bce__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0U];
            __Vtemp_hee3b0bce__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [1U][1U];
            __Vtemp_hee3b0bce__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [1U][2U];
            __Vtemp_hee3b0bce__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [1U][3U];
            __Vtemp_hee3b0bce__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [1U][4U];
            __Vtemp_hee3b0bce__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [1U][5U];
            __Vtemp_hee3b0bce__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [1U][6U];
            __Vtemp_hee3b0bce__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [1U][7U];
            __Vtemp_hee3b0bce__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [1U][8U];
            __Vtemp_hee3b0bce__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [1U][9U];
            __Vtemp_hee3b0bce__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xaU];
            __Vtemp_hee3b0bce__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xbU];
            __Vtemp_hee3b0bce__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xcU];
            __Vtemp_hee3b0bce__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xdU];
            __Vtemp_hee3b0bce__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xeU];
            __Vtemp_hee3b0bce__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xfU];
            __Vtemp_hee3b0bce__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x10U];
            __Vtemp_hee3b0bce__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x11U];
            __Vtemp_hee3b0bce__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x12U];
            __Vtemp_hee3b0bce__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x13U];
            __Vtemp_hee3b0bce__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x14U];
            __Vtemp_hee3b0bce__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x15U];
            __Vtemp_hee3b0bce__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x16U];
            __Vtemp_hee3b0bce__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x17U];
            VL_WRITEF("%08x ",768,__Vtemp_hee3b0bce__0.data());
            __Vtemp_hee3b0c96__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0U];
            __Vtemp_hee3b0c96__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [2U][1U];
            __Vtemp_hee3b0c96__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [2U][2U];
            __Vtemp_hee3b0c96__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [2U][3U];
            __Vtemp_hee3b0c96__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [2U][4U];
            __Vtemp_hee3b0c96__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [2U][5U];
            __Vtemp_hee3b0c96__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [2U][6U];
            __Vtemp_hee3b0c96__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [2U][7U];
            __Vtemp_hee3b0c96__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [2U][8U];
            __Vtemp_hee3b0c96__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [2U][9U];
            __Vtemp_hee3b0c96__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xaU];
            __Vtemp_hee3b0c96__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xbU];
            __Vtemp_hee3b0c96__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xcU];
            __Vtemp_hee3b0c96__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xdU];
            __Vtemp_hee3b0c96__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xeU];
            __Vtemp_hee3b0c96__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xfU];
            __Vtemp_hee3b0c96__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x10U];
            __Vtemp_hee3b0c96__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x11U];
            __Vtemp_hee3b0c96__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x12U];
            __Vtemp_hee3b0c96__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x13U];
            __Vtemp_hee3b0c96__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x14U];
            __Vtemp_hee3b0c96__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x15U];
            __Vtemp_hee3b0c96__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x16U];
            __Vtemp_hee3b0c96__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x17U];
            VL_WRITEF("%08x \n------------------\nW = ",
                      768,__Vtemp_hee3b0c96__0.data());
            __Vtemp_he02f21aa__0[0U] = vlSelf->pe_top__DOT__W_buffer
                [0U][0U];
            __Vtemp_he02f21aa__0[1U] = vlSelf->pe_top__DOT__W_buffer
                [0U][1U];
            __Vtemp_he02f21aa__0[2U] = vlSelf->pe_top__DOT__W_buffer
                [0U][2U];
            __Vtemp_he02f21aa__0[3U] = vlSelf->pe_top__DOT__W_buffer
                [0U][3U];
            __Vtemp_he02f21aa__0[4U] = vlSelf->pe_top__DOT__W_buffer
                [0U][4U];
            __Vtemp_he02f21aa__0[5U] = vlSelf->pe_top__DOT__W_buffer
                [0U][5U];
            __Vtemp_he02f21aa__0[6U] = vlSelf->pe_top__DOT__W_buffer
                [0U][6U];
            __Vtemp_he02f21aa__0[7U] = vlSelf->pe_top__DOT__W_buffer
                [0U][7U];
            VL_WRITEF("%08x ",256,__Vtemp_he02f21aa__0.data());
            __Vtemp_he02f2088__0[0U] = vlSelf->pe_top__DOT__W_buffer
                [1U][0U];
            __Vtemp_he02f2088__0[1U] = vlSelf->pe_top__DOT__W_buffer
                [1U][1U];
            __Vtemp_he02f2088__0[2U] = vlSelf->pe_top__DOT__W_buffer
                [1U][2U];
            __Vtemp_he02f2088__0[3U] = vlSelf->pe_top__DOT__W_buffer
                [1U][3U];
            __Vtemp_he02f2088__0[4U] = vlSelf->pe_top__DOT__W_buffer
                [1U][4U];
            __Vtemp_he02f2088__0[5U] = vlSelf->pe_top__DOT__W_buffer
                [1U][5U];
            __Vtemp_he02f2088__0[6U] = vlSelf->pe_top__DOT__W_buffer
                [1U][6U];
            __Vtemp_he02f2088__0[7U] = vlSelf->pe_top__DOT__W_buffer
                [1U][7U];
            VL_WRITEF("%08x \n",256,__Vtemp_he02f2088__0.data());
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
    // Init
    CData/*2:0*/ __Vdly__pe_top__DOT__im2col__DOT__state;
    __Vdly__pe_top__DOT__im2col__DOT__state = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__write_phase;
    __Vdly__pe_top__DOT__im2col__DOT__write_phase = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__fn_s;
    __Vdly__pe_top__DOT__im2col__DOT__fn_s = 0;
    IData/*31:0*/ __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg;
    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0;
    CData/*0:0*/ __Vdlyvdim0__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvdim0__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    CData/*0:0*/ __Vdlyvdim1__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvdim1__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    CData/*0:0*/ __Vdlyvdim2__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvdim2__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    CData/*1:0*/ __Vdlyvdim3__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvdim3__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvval__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    CData/*0:0*/ __Vdlyvset__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvset__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__fn_w;
    __Vdly__pe_top__DOT__im2col__DOT__fn_w = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__oh_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__ch_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0;
    CData/*0:0*/ __Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*1:0*/ __Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*0:0*/ __Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*1:0*/ __Vdlyvdim3__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim3__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*0:0*/ __Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__c_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__h_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__h_cnt = 0;
    // Body
    __Vdly__pe_top__DOT__im2col__DOT__h_cnt = vlSelf->pe_top__DOT__im2col__DOT__h_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__c_cnt = vlSelf->pe_top__DOT__im2col__DOT__c_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_cnt = vlSelf->pe_top__DOT__im2col__DOT__ch_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = vlSelf->pe_top__DOT__im2col__DOT__oh_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fn_w = vlSelf->pe_top__DOT__im2col__DOT__fn_w;
    __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt;
    vlSelf->__Vdly__pe_top__DOT__im2col_done = vlSelf->pe_top__DOT__im2col_done;
    __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg;
    __Vdly__pe_top__DOT__im2col__DOT__fn_s = vlSelf->pe_top__DOT__im2col__DOT__fn_s;
    __Vdly__pe_top__DOT__im2col__DOT__write_phase = vlSelf->pe_top__DOT__im2col__DOT__write_phase;
    __Vdly__pe_top__DOT__im2col__DOT__state = vlSelf->pe_top__DOT__im2col__DOT__state;
    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
        = vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg;
    __Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0 = 0U;
    __Vdlyvset__pe_top__DOT__im2col__DOT__weight_map__v0 = 0U;
    if (vlSelf->pe_top__DOT__rst_im2col) {
        if ((4U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state))) {
            if ((2U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state))) {
                if ((1U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state))) {
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                        = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                    __Vdly__pe_top__DOT__im2col__DOT__state = 3U;
                }
            } else if ((1U & (~ (IData)(vlSelf->pe_top__DOT__im2col__DOT__state)))) {
                if ((1U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase))) {
                    vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg 
                        = vlSelf->pe_top__DOT__im2col__DOT__weight_map
                        [vlSelf->pe_top__DOT__im2col__DOT__fn_s]
                        [((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt)) 
                          & (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt))]
                        [((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt)) 
                          & (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt))]
                        [vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt];
                    __Vdly__pe_top__DOT__im2col__DOT__write_phase = 2U;
                } else if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase))) {
                    vlSelf->pe_top__DOT__mem_wr_en = 1U;
                    __Vdly__pe_top__DOT__im2col__DOT__write_phase = 3U;
                } else if (VL_UNLIKELY((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase)))) {
                    vlSelf->pe_top__DOT__mem_wr_en = 0U;
                    __Vdly__pe_top__DOT__im2col__DOT__write_phase = 1U;
                    VL_WRITEF("Write Weight Map: FN=%1#, FH=%1#, FW=%1#, CH=%1#, Data=%x,ADDR=%x\n",
                              1,vlSelf->pe_top__DOT__im2col__DOT__fn_s,
                              1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt),
                              1,vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt,
                              2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt),
                              32,vlSelf->pe_top__DOT__im2col__DOT__weight_map
                              [vlSelf->pe_top__DOT__im2col__DOT__fn_s]
                              [((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt)) 
                                & (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt))]
                              [((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt)) 
                                & (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt))]
                              [vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt],
                              32,vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                    if (vlSelf->pe_top__DOT__im2col__DOT__fn_s) {
                        __Vdly__pe_top__DOT__im2col__DOT__fn_s = 0U;
                        if (vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt) {
                            vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt 
                                = (1U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt)));
                            __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                        } else {
                            vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt = 0U;
                            if (vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt) {
                                vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt 
                                    = (1U & ((IData)(1U) 
                                             + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt)));
                                __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                    = ((IData)(1U) 
                                       + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                            } else {
                                vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt = 0U;
                                if ((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt))) {
                                    __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0U;
                                    vlSelf->__Vdly__pe_top__DOT__im2col_done = 1U;
                                    vlSelf->pe_top__DOT__mem_wr_en = 0U;
                                    __Vdly__pe_top__DOT__im2col__DOT__state = 5U;
                                } else {
                                    __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt 
                                        = (3U & ((IData)(1U) 
                                                 + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt)));
                                    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                        = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                }
                            }
                        }
                    } else {
                        __Vdly__pe_top__DOT__im2col__DOT__fn_s 
                            = (1U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fn_s)));
                        __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                    }
                }
            }
        } else if ((2U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state))) {
            if (VL_UNLIKELY((1U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state)))) {
                vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_h3402b646__0 
                    = vlSelf->pe_top__DOT__data_rd;
                if (VL_LIKELY(((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt)) 
                               & (0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt))))) {
                    __Vdlyvval__pe_top__DOT__im2col__DOT__weight_map__v0 
                        = vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_h3402b646__0;
                    __Vdlyvset__pe_top__DOT__im2col__DOT__weight_map__v0 = 1U;
                    __Vdlyvdim3__pe_top__DOT__im2col__DOT__weight_map__v0 
                        = vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt;
                    __Vdlyvdim2__pe_top__DOT__im2col__DOT__weight_map__v0 
                        = vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt;
                    __Vdlyvdim1__pe_top__DOT__im2col__DOT__weight_map__v0 
                        = vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt;
                    __Vdlyvdim0__pe_top__DOT__im2col__DOT__weight_map__v0 
                        = vlSelf->pe_top__DOT__im2col__DOT__fn_w;
                }
                VL_WRITEF("Read Weight Map: FN=%1#, FH=%1#, FW=%1#, CH=%1#, Data=%x\n",
                          1,vlSelf->pe_top__DOT__im2col__DOT__fn_w,
                          1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt),
                          1,vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt,
                          2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt),
                          32,vlSelf->pe_top__DOT__data_rd);
                if ((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt))) {
                    __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = 0U;
                    if (vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt) {
                        vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt 
                            = (1U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt)));
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                    } else {
                        vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt = 0U;
                        if (vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt) {
                            vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt 
                                = (1U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt)));
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                        } else {
                            vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt = 0U;
                            if (vlSelf->pe_top__DOT__im2col__DOT__fn_w) {
                                __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = 0x1000U;
                                __Vdly__pe_top__DOT__im2col__DOT__fn_w = 0U;
                                __Vdly__pe_top__DOT__im2col__DOT__state = 4U;
                                __Vdly__pe_top__DOT__im2col__DOT__write_phase = 1U;
                            } else {
                                __Vdly__pe_top__DOT__im2col__DOT__fn_w 
                                    = (1U & ((IData)(1U) 
                                             + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fn_w)));
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                                    = ((IData)(1U) 
                                       + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                            }
                        }
                    }
                } else {
                    __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt 
                        = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt)));
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                        = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                }
            } else if ((1U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase))) {
                vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h 
                    = ((IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt) 
                       + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt));
                vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w 
                    = ((IData)(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt) 
                       + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt));
                vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val 
                    = ((((VL_LTES_III(32, 0U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h) 
                          & VL_GTS_III(32, 3U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h)) 
                         & VL_LTES_III(32, 0U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w)) 
                        & VL_GTS_III(32, 1U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w))
                        ? vlSelf->pe_top__DOT__im2col__DOT__feature_map
                       [((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_s)) 
                         & (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_s))]
                       [((2U >= (3U & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h))
                          ? (3U & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h)
                          : 0U)][((0U >= (1U & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w)) 
                                  & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w)]
                       [vlSelf->pe_top__DOT__im2col__DOT__ch_cnt]
                        : 0U);
                __Vdly__pe_top__DOT__im2col__DOT__write_phase = 2U;
                vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg 
                    = vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val;
            } else if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase))) {
                vlSelf->pe_top__DOT__mem_wr_en = 1U;
                __Vdly__pe_top__DOT__im2col__DOT__write_phase = 3U;
            } else if (VL_UNLIKELY((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase)))) {
                vlSelf->pe_top__DOT__mem_wr_en = 0U;
                __Vdly__pe_top__DOT__im2col__DOT__write_phase = 1U;
                VL_WRITEF("Write Im2Col: N=%1#, OH=%1#, OW=%1#, FH=%1#, FW=%1#, CH=%1#, SrcH=%11d, SrcW=%11d, Data=%x,ADDR=%x\n",
                          1,vlSelf->pe_top__DOT__im2col__DOT__n_s,
                          2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt),
                          1,vlSelf->pe_top__DOT__im2col__DOT__ow_cnt,
                          1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),
                          1,vlSelf->pe_top__DOT__im2col__DOT__fw_cnt,
                          2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt),
                          32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h,
                          32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w,
                          32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val,
                          32,vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                if (vlSelf->pe_top__DOT__im2col__DOT__fw_cnt) {
                    vlSelf->pe_top__DOT__im2col__DOT__fw_cnt 
                        = (1U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt)));
                    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                        = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                } else {
                    vlSelf->pe_top__DOT__im2col__DOT__fw_cnt = 0U;
                    if (vlSelf->pe_top__DOT__im2col__DOT__fh_cnt) {
                        vlSelf->pe_top__DOT__im2col__DOT__fh_cnt 
                            = (1U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt)));
                        __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                    } else {
                        vlSelf->pe_top__DOT__im2col__DOT__fh_cnt = 0U;
                        if (vlSelf->pe_top__DOT__im2col__DOT__ow_cnt) {
                            vlSelf->pe_top__DOT__im2col__DOT__ow_cnt 
                                = (1U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt)));
                            __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                        } else {
                            vlSelf->pe_top__DOT__im2col__DOT__ow_cnt = 0U;
                            if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt))) {
                                __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0U;
                                if ((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt))) {
                                    __Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0U;
                                    if (vlSelf->pe_top__DOT__im2col__DOT__n_s) {
                                        vlSelf->pe_top__DOT__im2col__DOT__n_s 
                                            = (1U & 
                                               ((IData)(1U) 
                                                + (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_s)));
                                        __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                            = ((IData)(1U) 
                                               + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                    } else {
                                        vlSelf->pe_top__DOT__im2col__DOT__n_s = 0U;
                                        __Vdly__pe_top__DOT__im2col__DOT__state = 7U;
                                        vlSelf->pe_top__DOT__mem_wr_en = 0U;
                                    }
                                } else {
                                    __Vdly__pe_top__DOT__im2col__DOT__ch_cnt 
                                        = (3U & ((IData)(1U) 
                                                 + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt)));
                                    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                        = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                }
                            } else {
                                __Vdly__pe_top__DOT__im2col__DOT__oh_cnt 
                                    = (3U & ((IData)(1U) 
                                             + (IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt)));
                                __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                    = ((IData)(1U) 
                                       + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                            }
                        }
                    }
                }
            }
        } else if (VL_UNLIKELY((1U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state)))) {
            vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_h0e1daf2d__0 
                = vlSelf->pe_top__DOT__data_rd;
            if (VL_LIKELY(((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__w_cnt)) 
                           & ((2U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt)) 
                              & (0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_cnt)))))) {
                __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0 
                    = vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_h0e1daf2d__0;
                __Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0 = 1U;
                __Vdlyvdim3__pe_top__DOT__im2col__DOT__feature_map__v0 
                    = vlSelf->pe_top__DOT__im2col__DOT__c_cnt;
                __Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0 
                    = vlSelf->pe_top__DOT__im2col__DOT__w_cnt;
                __Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0 
                    = vlSelf->pe_top__DOT__im2col__DOT__h_cnt;
                __Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0 
                    = vlSelf->pe_top__DOT__im2col__DOT__n_cnt;
            }
            VL_WRITEF("Read Feature Map: N=%1#, H=%1#, W=%1#, C=%1#, Data=%x\n",
                      1,vlSelf->pe_top__DOT__im2col__DOT__n_cnt,
                      2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt),
                      1,vlSelf->pe_top__DOT__im2col__DOT__w_cnt,
                      2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt),
                      32,vlSelf->pe_top__DOT__data_rd);
            if ((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt))) {
                __Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0U;
                if (vlSelf->pe_top__DOT__im2col__DOT__w_cnt) {
                    vlSelf->pe_top__DOT__im2col__DOT__w_cnt 
                        = (1U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__w_cnt)));
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                        = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                } else {
                    vlSelf->pe_top__DOT__im2col__DOT__w_cnt = 0U;
                    if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt))) {
                        __Vdly__pe_top__DOT__im2col__DOT__h_cnt = 0U;
                        if (vlSelf->pe_top__DOT__im2col__DOT__n_cnt) {
                            vlSelf->pe_top__DOT__im2col__DOT__n_cnt 
                                = (1U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_cnt)));
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                        } else {
                            vlSelf->pe_top__DOT__im2col__DOT__n_cnt = 0U;
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg = 0x1000U;
                            __Vdly__pe_top__DOT__im2col__DOT__state = 2U;
                            __Vdly__pe_top__DOT__im2col__DOT__write_phase = 1U;
                        }
                    } else {
                        __Vdly__pe_top__DOT__im2col__DOT__h_cnt 
                            = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt)));
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                    }
                }
            } else {
                __Vdly__pe_top__DOT__im2col__DOT__c_cnt 
                    = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt)));
                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                    = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
            }
        } else {
            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
            __Vdly__pe_top__DOT__im2col__DOT__state = 1U;
        }
    } else {
        vlSelf->pe_top__DOT__im2col__DOT__n_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__h_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__w_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__n_s = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__ow_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fh_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fw_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fn_w = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = 0x2000U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fn_s = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__state = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col_done = 0U;
        vlSelf->pe_top__DOT__mem_wr_en = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg = 0U;
    }
    vlSelf->pe_top__DOT__im2col__DOT__state = __Vdly__pe_top__DOT__im2col__DOT__state;
    vlSelf->pe_top__DOT__im2col__DOT__write_phase = __Vdly__pe_top__DOT__im2col__DOT__write_phase;
    vlSelf->pe_top__DOT__im2col__DOT__fn_s = __Vdly__pe_top__DOT__im2col__DOT__fn_s;
    vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg = __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg;
    vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt = __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt = __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fn_w = __Vdly__pe_top__DOT__im2col__DOT__fn_w;
    vlSelf->pe_top__DOT__im2col__DOT__oh_cnt = __Vdly__pe_top__DOT__im2col__DOT__oh_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ch_cnt = __Vdly__pe_top__DOT__im2col__DOT__ch_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__c_cnt = __Vdly__pe_top__DOT__im2col__DOT__c_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__h_cnt = __Vdly__pe_top__DOT__im2col__DOT__h_cnt;
    if (__Vdlyvset__pe_top__DOT__im2col__DOT__weight_map__v0) {
        vlSelf->pe_top__DOT__im2col__DOT__weight_map[__Vdlyvdim0__pe_top__DOT__im2col__DOT__weight_map__v0][__Vdlyvdim1__pe_top__DOT__im2col__DOT__weight_map__v0][__Vdlyvdim2__pe_top__DOT__im2col__DOT__weight_map__v0][__Vdlyvdim3__pe_top__DOT__im2col__DOT__weight_map__v0] 
            = __Vdlyvval__pe_top__DOT__im2col__DOT__weight_map__v0;
    }
    if (__Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0) {
        vlSelf->pe_top__DOT__im2col__DOT__feature_map[__Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0][__Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0][__Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0][__Vdlyvdim3__pe_top__DOT__im2col__DOT__feature_map__v0] 
            = __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0;
    }
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__4(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__4\n"); );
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

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__5(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__5\n"); );
    // Init
    VlWide<5>/*159:0*/ __Vtemp_h4d31bc9d__0;
    // Body
    vlSelf->pe_top__DOT__data_rd = ((0x4fffU >= (0x7fffU 
                                                 & vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg))
                                     ? vlSelf->pe_top__DOT__mem
                                    [(0x7fffU & vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg)]
                                     : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__0);
    if ((0U == (IData)(vlSelf->pe_top__DOT__state))) {
        vlSelf->pe_top__DOT__rst_im2col = 0U;
        vlSelf->pe_top__DOT__rst_systolic = 0U;
        vlSelf->__Vdly__pe_top__DOT__state = ((IData)(vlSelf->pe_top__DOT__rst_n)
                                               ? 1U
                                               : 0U);
    } else if ((1U == (IData)(vlSelf->pe_top__DOT__state))) {
        vlSelf->pe_top__DOT__rst_im2col = 1U;
        vlSelf->pe_top__DOT__rst_systolic = 0U;
        if (VL_UNLIKELY(vlSelf->pe_top__DOT__im2col_done)) {
            VL_WRITEF("Completed writing im2col. Dumping contents:\n");
            vlSelf->pe_top__DOT__pc = 2U;
            vlSelf->pe_top__DOT__ph = 4U;
            VL_WRITEF("im2col[0][0] = %0x\n",32,vlSelf->pe_top__DOT__mem
                      [0x2000U]);
            vlSelf->__Vdly__pe_top__DOT__state = 2U;
            VL_WRITEF("im2col[0][1] = %0x\nim2col[0][2] = %0x\nim2col[1][0] = %0x\nim2col[1][1] = %0x\nim2col[1][2] = %0x\nim2col[2][0] = %0x\nim2col[2][1] = %0x\nim2col[2][2] = %0x\nim2col[3][0] = %0x\nim2col[3][1] = %0x\nim2col[3][2] = %0x\nCompleted writing weight. Dumping contents:\nweight[0][0] = %0x\nweight[0][1] = %0x\nweight[1][0] = %0x\nweight[1][1] = %0x\nweight[2][0] = %0x\nweight[2][1] = %0x\nweight[3][0] = %0x\nweight[3][1] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x2001U],
                      32,vlSelf->pe_top__DOT__mem[0x2002U],
                      32,vlSelf->pe_top__DOT__mem[0x2003U],
                      32,vlSelf->pe_top__DOT__mem[0x2004U],
                      32,vlSelf->pe_top__DOT__mem[0x2005U],
                      32,vlSelf->pe_top__DOT__mem[0x2006U],
                      32,vlSelf->pe_top__DOT__mem[0x2007U],
                      32,vlSelf->pe_top__DOT__mem[0x2008U],
                      32,vlSelf->pe_top__DOT__mem[0x2009U],
                      32,vlSelf->pe_top__DOT__mem[0x200aU],
                      32,vlSelf->pe_top__DOT__mem[0x200bU],
                      32,vlSelf->pe_top__DOT__mem[0x1000U],
                      32,vlSelf->pe_top__DOT__mem[0x1001U],
                      32,vlSelf->pe_top__DOT__mem[0x1002U],
                      32,vlSelf->pe_top__DOT__mem[0x1003U],
                      32,vlSelf->pe_top__DOT__mem[0x1004U],
                      32,vlSelf->pe_top__DOT__mem[0x1005U],
                      32,vlSelf->pe_top__DOT__mem[0x1006U],
                      32,vlSelf->pe_top__DOT__mem[0x1007U]);
            __Vtemp_h4d31bc9d__0[0U] = 0x2e747874U;
            __Vtemp_h4d31bc9d__0[1U] = 0x5f6f7574U;
            __Vtemp_h4d31bc9d__0[2U] = 0x2f6d656dU;
            __Vtemp_h4d31bc9d__0[3U] = 0x2f6d656dU;
            __Vtemp_h4d31bc9d__0[4U] = 0x2e2eU;
            VL_WRITEMEM_N(true, 32, 20480, 0, VL_CVT_PACK_STR_NW(5, __Vtemp_h4d31bc9d__0)
                          ,  &(vlSelf->pe_top__DOT__mem)
                          , 0, ~0ULL);
        } else {
            vlSelf->__Vdly__pe_top__DOT__state = 1U;
        }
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

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__6(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__6\n"); );
    // Body
    vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg;
    vlSelf->pe_top__DOT__im2col_done = vlSelf->__Vdly__pe_top__DOT__im2col_done;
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
    if (vlSelf->__VnbaTriggered.at(3U)) {
        Vtop___024root___nba_sequent__TOP__3(vlSelf);
        vlSelf->__Vm_traceActivity[2U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(1U)) {
        Vtop___024root___nba_sequent__TOP__4(vlSelf);
        vlSelf->__Vm_traceActivity[3U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(0U)) {
        Vtop___024root___nba_sequent__TOP__5(vlSelf);
        vlSelf->__Vm_traceActivity[4U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(3U)) {
        Vtop___024root___nba_sequent__TOP__6(vlSelf);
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
    VlTriggerVec<4> __VpreTriggered;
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
