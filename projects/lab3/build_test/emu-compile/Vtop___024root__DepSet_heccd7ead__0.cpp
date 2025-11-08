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
    // Init
    IData/*31:0*/ __Vdly__pe_top__DOT__X_count;
    __Vdly__pe_top__DOT__X_count = 0;
    VlWide<24>/*767:0*/ __Vtemp_h2e9e6bff__0;
    VlWide<8>/*255:0*/ __Vtemp_h2b9a3030__0;
    // Body
    __Vdly__pe_top__DOT__X_count = vlSelf->pe_top__DOT__X_count;
    if (vlSelf->pe_top__DOT__rst_systolic) {
        __Vdly__pe_top__DOT__X_count = ((IData)(1U) 
                                        + vlSelf->pe_top__DOT__X_count);
        if (VL_UNLIKELY((0x12U > vlSelf->pe_top__DOT__X_count))) {
            if ((0x11U >= (0x1fU & vlSelf->pe_top__DOT__X_count))) {
                vlSelf->pe_top__DOT__X[0U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0U];
                vlSelf->pe_top__DOT__X[1U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][1U];
                vlSelf->pe_top__DOT__X[2U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][2U];
                vlSelf->pe_top__DOT__X[3U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][3U];
                vlSelf->pe_top__DOT__X[4U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][4U];
                vlSelf->pe_top__DOT__X[5U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][5U];
                vlSelf->pe_top__DOT__X[6U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][6U];
                vlSelf->pe_top__DOT__X[7U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][7U];
                vlSelf->pe_top__DOT__X[8U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][8U];
                vlSelf->pe_top__DOT__X[9U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][9U];
                vlSelf->pe_top__DOT__X[0xaU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xaU];
                vlSelf->pe_top__DOT__X[0xbU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xbU];
                vlSelf->pe_top__DOT__X[0xcU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xcU];
                vlSelf->pe_top__DOT__X[0xdU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xdU];
                vlSelf->pe_top__DOT__X[0xeU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xeU];
                vlSelf->pe_top__DOT__X[0xfU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xfU];
                vlSelf->pe_top__DOT__X[0x10U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x10U];
                vlSelf->pe_top__DOT__X[0x11U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x11U];
                vlSelf->pe_top__DOT__X[0x12U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x12U];
                vlSelf->pe_top__DOT__X[0x13U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x13U];
                vlSelf->pe_top__DOT__X[0x14U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x14U];
                vlSelf->pe_top__DOT__X[0x15U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x15U];
                vlSelf->pe_top__DOT__X[0x16U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x16U];
                vlSelf->pe_top__DOT__X[0x17U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x17U];
                vlSelf->pe_top__DOT__W[0U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0U];
                vlSelf->pe_top__DOT__W[1U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][1U];
                vlSelf->pe_top__DOT__W[2U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][2U];
                vlSelf->pe_top__DOT__W[3U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][3U];
                vlSelf->pe_top__DOT__W[4U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][4U];
                vlSelf->pe_top__DOT__W[5U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][5U];
                vlSelf->pe_top__DOT__W[6U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][6U];
                vlSelf->pe_top__DOT__W[7U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][7U];
            } else {
                vlSelf->pe_top__DOT__X[0U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0U];
                vlSelf->pe_top__DOT__X[1U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[1U];
                vlSelf->pe_top__DOT__X[2U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[2U];
                vlSelf->pe_top__DOT__X[3U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[3U];
                vlSelf->pe_top__DOT__X[4U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[4U];
                vlSelf->pe_top__DOT__X[5U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[5U];
                vlSelf->pe_top__DOT__X[6U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[6U];
                vlSelf->pe_top__DOT__X[7U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[7U];
                vlSelf->pe_top__DOT__X[8U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[8U];
                vlSelf->pe_top__DOT__X[9U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[9U];
                vlSelf->pe_top__DOT__X[0xaU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xaU];
                vlSelf->pe_top__DOT__X[0xbU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xbU];
                vlSelf->pe_top__DOT__X[0xcU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xcU];
                vlSelf->pe_top__DOT__X[0xdU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xdU];
                vlSelf->pe_top__DOT__X[0xeU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xeU];
                vlSelf->pe_top__DOT__X[0xfU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0xfU];
                vlSelf->pe_top__DOT__X[0x10U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x10U];
                vlSelf->pe_top__DOT__X[0x11U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x11U];
                vlSelf->pe_top__DOT__X[0x12U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x12U];
                vlSelf->pe_top__DOT__X[0x13U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x13U];
                vlSelf->pe_top__DOT__X[0x14U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x14U];
                vlSelf->pe_top__DOT__X[0x15U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x15U];
                vlSelf->pe_top__DOT__X[0x16U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x16U];
                vlSelf->pe_top__DOT__X[0x17U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__0[0x17U];
                vlSelf->pe_top__DOT__W[0U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[0U];
                vlSelf->pe_top__DOT__W[1U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[1U];
                vlSelf->pe_top__DOT__W[2U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[2U];
                vlSelf->pe_top__DOT__W[3U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[3U];
                vlSelf->pe_top__DOT__W[4U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[4U];
                vlSelf->pe_top__DOT__W[5U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[5U];
                vlSelf->pe_top__DOT__W[6U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[6U];
                vlSelf->pe_top__DOT__W[7U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__0[7U];
            }
            VL_WRITEF("Systolic Array Input at time %0t:\nX = ",
                      64,VL_TIME_UNITED_Q(1000),-9);
            if ((0x11U >= (0x1fU & vlSelf->pe_top__DOT__X_count))) {
                __Vtemp_h2e9e6bff__0[0U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0U];
                __Vtemp_h2e9e6bff__0[1U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][1U];
                __Vtemp_h2e9e6bff__0[2U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][2U];
                __Vtemp_h2e9e6bff__0[3U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][3U];
                __Vtemp_h2e9e6bff__0[4U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][4U];
                __Vtemp_h2e9e6bff__0[5U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][5U];
                __Vtemp_h2e9e6bff__0[6U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][6U];
                __Vtemp_h2e9e6bff__0[7U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][7U];
                __Vtemp_h2e9e6bff__0[8U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][8U];
                __Vtemp_h2e9e6bff__0[9U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][9U];
                __Vtemp_h2e9e6bff__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xaU];
                __Vtemp_h2e9e6bff__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xbU];
                __Vtemp_h2e9e6bff__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xcU];
                __Vtemp_h2e9e6bff__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xdU];
                __Vtemp_h2e9e6bff__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xeU];
                __Vtemp_h2e9e6bff__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0xfU];
                __Vtemp_h2e9e6bff__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x10U];
                __Vtemp_h2e9e6bff__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x11U];
                __Vtemp_h2e9e6bff__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x12U];
                __Vtemp_h2e9e6bff__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x13U];
                __Vtemp_h2e9e6bff__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x14U];
                __Vtemp_h2e9e6bff__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x15U];
                __Vtemp_h2e9e6bff__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x16U];
                __Vtemp_h2e9e6bff__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0x17U];
            } else {
                __Vtemp_h2e9e6bff__0[0U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0U];
                __Vtemp_h2e9e6bff__0[1U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[1U];
                __Vtemp_h2e9e6bff__0[2U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[2U];
                __Vtemp_h2e9e6bff__0[3U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[3U];
                __Vtemp_h2e9e6bff__0[4U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[4U];
                __Vtemp_h2e9e6bff__0[5U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[5U];
                __Vtemp_h2e9e6bff__0[6U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[6U];
                __Vtemp_h2e9e6bff__0[7U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[7U];
                __Vtemp_h2e9e6bff__0[8U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[8U];
                __Vtemp_h2e9e6bff__0[9U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[9U];
                __Vtemp_h2e9e6bff__0[0xaU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xaU];
                __Vtemp_h2e9e6bff__0[0xbU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xbU];
                __Vtemp_h2e9e6bff__0[0xcU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xcU];
                __Vtemp_h2e9e6bff__0[0xdU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xdU];
                __Vtemp_h2e9e6bff__0[0xeU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xeU];
                __Vtemp_h2e9e6bff__0[0xfU] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0xfU];
                __Vtemp_h2e9e6bff__0[0x10U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x10U];
                __Vtemp_h2e9e6bff__0[0x11U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x11U];
                __Vtemp_h2e9e6bff__0[0x12U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x12U];
                __Vtemp_h2e9e6bff__0[0x13U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x13U];
                __Vtemp_h2e9e6bff__0[0x14U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x14U];
                __Vtemp_h2e9e6bff__0[0x15U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x15U];
                __Vtemp_h2e9e6bff__0[0x16U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x16U];
                __Vtemp_h2e9e6bff__0[0x17U] = vlSelf->pe_top__DOT____Vxrand_h2e18e29f__1[0x17U];
            }
            VL_WRITEF("%08x \nW = ",768,__Vtemp_h2e9e6bff__0.data());
            if ((0x11U >= (0x1fU & vlSelf->pe_top__DOT__X_count))) {
                __Vtemp_h2b9a3030__0[0U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][0U];
                __Vtemp_h2b9a3030__0[1U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][1U];
                __Vtemp_h2b9a3030__0[2U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][2U];
                __Vtemp_h2b9a3030__0[3U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][3U];
                __Vtemp_h2b9a3030__0[4U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][4U];
                __Vtemp_h2b9a3030__0[5U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][5U];
                __Vtemp_h2b9a3030__0[6U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][6U];
                __Vtemp_h2b9a3030__0[7U] = vlSelf->pe_top__DOT__W_buffer
                    [(0x1fU & vlSelf->pe_top__DOT__X_count)][7U];
            } else {
                __Vtemp_h2b9a3030__0[0U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[0U];
                __Vtemp_h2b9a3030__0[1U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[1U];
                __Vtemp_h2b9a3030__0[2U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[2U];
                __Vtemp_h2b9a3030__0[3U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[3U];
                __Vtemp_h2b9a3030__0[4U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[4U];
                __Vtemp_h2b9a3030__0[5U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[5U];
                __Vtemp_h2b9a3030__0[6U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[6U];
                __Vtemp_h2b9a3030__0[7U] = vlSelf->pe_top__DOT____Vxrand_h4f4dc670__1[7U];
            }
            VL_WRITEF("%08x \n",256,__Vtemp_h2b9a3030__0.data());
        } else if ((0x16U > vlSelf->pe_top__DOT__X_count)) {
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

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__2(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__2\n"); );
    // Init
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v0;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v0 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v0;
    __Vdlyvval__pe_top__DOT__W_buffer__v0 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v1;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v1 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v1;
    __Vdlyvval__pe_top__DOT__W_buffer__v1 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v2;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v2 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v2;
    __Vdlyvval__pe_top__DOT__W_buffer__v2 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v3;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v3 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v3;
    __Vdlyvval__pe_top__DOT__W_buffer__v3 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v4;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v4 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v4;
    __Vdlyvval__pe_top__DOT__W_buffer__v4 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v5;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v5 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v5;
    __Vdlyvval__pe_top__DOT__W_buffer__v5 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v6;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v6 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v6;
    __Vdlyvval__pe_top__DOT__W_buffer__v6 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v7;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v7 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v7;
    __Vdlyvval__pe_top__DOT__W_buffer__v7 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v8;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v8 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v8;
    __Vdlyvval__pe_top__DOT__W_buffer__v8 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v9;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v9 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v9;
    __Vdlyvval__pe_top__DOT__W_buffer__v9 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v10;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v10 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v10;
    __Vdlyvval__pe_top__DOT__W_buffer__v10 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v11;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v11 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v11;
    __Vdlyvval__pe_top__DOT__W_buffer__v11 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v12;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v12 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v12;
    __Vdlyvval__pe_top__DOT__W_buffer__v12 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v13;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v13 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v13;
    __Vdlyvval__pe_top__DOT__W_buffer__v13 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v14;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v14 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v14;
    __Vdlyvval__pe_top__DOT__W_buffer__v14 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v15;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v15 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v15;
    __Vdlyvval__pe_top__DOT__W_buffer__v15 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v16;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v16 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v16;
    __Vdlyvval__pe_top__DOT__W_buffer__v16 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v17;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v17 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v17;
    __Vdlyvval__pe_top__DOT__W_buffer__v17 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v18;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v18 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v18;
    __Vdlyvval__pe_top__DOT__W_buffer__v18 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v19;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v19 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v19;
    __Vdlyvval__pe_top__DOT__W_buffer__v19 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v20;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v20 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v20;
    __Vdlyvval__pe_top__DOT__W_buffer__v20 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v21;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v21 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v21;
    __Vdlyvval__pe_top__DOT__W_buffer__v21 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v22;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v22 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v22;
    __Vdlyvval__pe_top__DOT__W_buffer__v22 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v23;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v23 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v23;
    __Vdlyvval__pe_top__DOT__W_buffer__v23 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v24;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v24 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v24;
    __Vdlyvval__pe_top__DOT__W_buffer__v24 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v25;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v25 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v25;
    __Vdlyvval__pe_top__DOT__W_buffer__v25 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v26;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v26 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v26;
    __Vdlyvval__pe_top__DOT__W_buffer__v26 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v27;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v27 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v27;
    __Vdlyvval__pe_top__DOT__W_buffer__v27 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v28;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v28 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v28;
    __Vdlyvval__pe_top__DOT__W_buffer__v28 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v29;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v29 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v29;
    __Vdlyvval__pe_top__DOT__W_buffer__v29 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v30;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v30 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v30;
    __Vdlyvval__pe_top__DOT__W_buffer__v30 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v31;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v31 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v31;
    __Vdlyvval__pe_top__DOT__W_buffer__v31 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v32;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v32 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v32;
    __Vdlyvval__pe_top__DOT__W_buffer__v32 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v33;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v33 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v33;
    __Vdlyvval__pe_top__DOT__W_buffer__v33 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v34;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v34 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v34;
    __Vdlyvval__pe_top__DOT__W_buffer__v34 = 0;
    CData/*7:0*/ __Vdlyvlsb__pe_top__DOT__W_buffer__v35;
    __Vdlyvlsb__pe_top__DOT__W_buffer__v35 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__W_buffer__v35;
    __Vdlyvval__pe_top__DOT__W_buffer__v35 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v0;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v0 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v0;
    __Vdlyvval__pe_top__DOT__X_buffer__v0 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v1;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v1 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v1;
    __Vdlyvval__pe_top__DOT__X_buffer__v1 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v2;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v2 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v2;
    __Vdlyvval__pe_top__DOT__X_buffer__v2 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v3;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v3 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v3;
    __Vdlyvval__pe_top__DOT__X_buffer__v3 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v4;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v4 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v4;
    __Vdlyvval__pe_top__DOT__X_buffer__v4 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v5;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v5 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v5;
    __Vdlyvval__pe_top__DOT__X_buffer__v5 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v6;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v6 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v6;
    __Vdlyvval__pe_top__DOT__X_buffer__v6 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v7;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v7 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v7;
    __Vdlyvval__pe_top__DOT__X_buffer__v7 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v8;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v8 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v8;
    __Vdlyvval__pe_top__DOT__X_buffer__v8 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v9;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v9 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v9;
    __Vdlyvval__pe_top__DOT__X_buffer__v9 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v10;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v10 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v10;
    __Vdlyvval__pe_top__DOT__X_buffer__v10 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v11;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v11 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v11;
    __Vdlyvval__pe_top__DOT__X_buffer__v11 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v12;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v12 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v12;
    __Vdlyvval__pe_top__DOT__X_buffer__v12 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v13;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v13 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v13;
    __Vdlyvval__pe_top__DOT__X_buffer__v13 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v14;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v14 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v14;
    __Vdlyvval__pe_top__DOT__X_buffer__v14 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v15;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v15 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v15;
    __Vdlyvval__pe_top__DOT__X_buffer__v15 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v16;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v16 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v16;
    __Vdlyvval__pe_top__DOT__X_buffer__v16 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v17;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v17 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v17;
    __Vdlyvval__pe_top__DOT__X_buffer__v17 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v18;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v18 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v18;
    __Vdlyvval__pe_top__DOT__X_buffer__v18 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v19;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v19 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v19;
    __Vdlyvval__pe_top__DOT__X_buffer__v19 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v20;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v20 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v20;
    __Vdlyvval__pe_top__DOT__X_buffer__v20 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v21;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v21 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v21;
    __Vdlyvval__pe_top__DOT__X_buffer__v21 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v22;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v22 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v22;
    __Vdlyvval__pe_top__DOT__X_buffer__v22 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v23;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v23 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v23;
    __Vdlyvval__pe_top__DOT__X_buffer__v23 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v24;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v24 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v24;
    __Vdlyvval__pe_top__DOT__X_buffer__v24 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v25;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v25 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v25;
    __Vdlyvval__pe_top__DOT__X_buffer__v25 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v26;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v26 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v26;
    __Vdlyvval__pe_top__DOT__X_buffer__v26 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v27;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v27 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v27;
    __Vdlyvval__pe_top__DOT__X_buffer__v27 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v28;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v28 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v28;
    __Vdlyvval__pe_top__DOT__X_buffer__v28 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v29;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v29 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v29;
    __Vdlyvval__pe_top__DOT__X_buffer__v29 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v30;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v30 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v30;
    __Vdlyvval__pe_top__DOT__X_buffer__v30 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v31;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v31 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v31;
    __Vdlyvval__pe_top__DOT__X_buffer__v31 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v32;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v32 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v32;
    __Vdlyvval__pe_top__DOT__X_buffer__v32 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v33;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v33 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v33;
    __Vdlyvval__pe_top__DOT__X_buffer__v33 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v34;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v34 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v34;
    __Vdlyvval__pe_top__DOT__X_buffer__v34 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v35;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v35 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v35;
    __Vdlyvval__pe_top__DOT__X_buffer__v35 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v36;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v36 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v36;
    __Vdlyvval__pe_top__DOT__X_buffer__v36 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v37;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v37 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v37;
    __Vdlyvval__pe_top__DOT__X_buffer__v37 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v38;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v38 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v38;
    __Vdlyvval__pe_top__DOT__X_buffer__v38 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v39;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v39 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v39;
    __Vdlyvval__pe_top__DOT__X_buffer__v39 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v40;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v40 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v40;
    __Vdlyvval__pe_top__DOT__X_buffer__v40 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v41;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v41 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v41;
    __Vdlyvval__pe_top__DOT__X_buffer__v41 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v42;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v42 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v42;
    __Vdlyvval__pe_top__DOT__X_buffer__v42 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v43;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v43 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v43;
    __Vdlyvval__pe_top__DOT__X_buffer__v43 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v44;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v44 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v44;
    __Vdlyvval__pe_top__DOT__X_buffer__v44 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v45;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v45 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v45;
    __Vdlyvval__pe_top__DOT__X_buffer__v45 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v46;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v46 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v46;
    __Vdlyvval__pe_top__DOT__X_buffer__v46 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v47;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v47 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v47;
    __Vdlyvval__pe_top__DOT__X_buffer__v47 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v48;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v48 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v48;
    __Vdlyvval__pe_top__DOT__X_buffer__v48 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v49;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v49 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v49;
    __Vdlyvval__pe_top__DOT__X_buffer__v49 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v50;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v50 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v50;
    __Vdlyvval__pe_top__DOT__X_buffer__v50 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v51;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v51 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v51;
    __Vdlyvval__pe_top__DOT__X_buffer__v51 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v52;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v52 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v52;
    __Vdlyvval__pe_top__DOT__X_buffer__v52 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v53;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v53 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v53;
    __Vdlyvval__pe_top__DOT__X_buffer__v53 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v54;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v54 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v54;
    __Vdlyvval__pe_top__DOT__X_buffer__v54 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v55;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v55 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v55;
    __Vdlyvval__pe_top__DOT__X_buffer__v55 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v56;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v56 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v56;
    __Vdlyvval__pe_top__DOT__X_buffer__v56 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v57;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v57 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v57;
    __Vdlyvval__pe_top__DOT__X_buffer__v57 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v58;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v58 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v58;
    __Vdlyvval__pe_top__DOT__X_buffer__v58 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v59;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v59 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v59;
    __Vdlyvval__pe_top__DOT__X_buffer__v59 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v60;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v60 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v60;
    __Vdlyvval__pe_top__DOT__X_buffer__v60 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v61;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v61 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v61;
    __Vdlyvval__pe_top__DOT__X_buffer__v61 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v62;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v62 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v62;
    __Vdlyvval__pe_top__DOT__X_buffer__v62 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v63;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v63 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v63;
    __Vdlyvval__pe_top__DOT__X_buffer__v63 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v64;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v64 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v64;
    __Vdlyvval__pe_top__DOT__X_buffer__v64 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v65;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v65 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v65;
    __Vdlyvval__pe_top__DOT__X_buffer__v65 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v66;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v66 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v66;
    __Vdlyvval__pe_top__DOT__X_buffer__v66 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v67;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v67 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v67;
    __Vdlyvval__pe_top__DOT__X_buffer__v67 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v68;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v68 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v68;
    __Vdlyvval__pe_top__DOT__X_buffer__v68 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v69;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v69 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v69;
    __Vdlyvval__pe_top__DOT__X_buffer__v69 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v70;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v70 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v70;
    __Vdlyvval__pe_top__DOT__X_buffer__v70 = 0;
    SData/*9:0*/ __Vdlyvlsb__pe_top__DOT__X_buffer__v71;
    __Vdlyvlsb__pe_top__DOT__X_buffer__v71 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__X_buffer__v71;
    __Vdlyvval__pe_top__DOT__X_buffer__v71 = 0;
    // Body
    __Vdlyvval__pe_top__DOT__W_buffer__v0 = vlSelf->pe_top__DOT__mem
        [0x1000U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v0 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v1 = vlSelf->pe_top__DOT__mem
        [0x1001U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v1 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v2 = vlSelf->pe_top__DOT__mem
        [0x1002U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v2 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v3 = vlSelf->pe_top__DOT__mem
        [0x1003U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v3 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v4 = vlSelf->pe_top__DOT__mem
        [0x1004U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v4 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v5 = vlSelf->pe_top__DOT__mem
        [0x1005U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v5 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v6 = vlSelf->pe_top__DOT__mem
        [0x1006U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v6 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v7 = vlSelf->pe_top__DOT__mem
        [0x1007U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v7 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v8 = vlSelf->pe_top__DOT__mem
        [0x1008U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v8 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v9 = vlSelf->pe_top__DOT__mem
        [0x1009U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v9 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v10 = vlSelf->pe_top__DOT__mem
        [0x100aU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v10 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v11 = vlSelf->pe_top__DOT__mem
        [0x100bU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v11 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v12 = vlSelf->pe_top__DOT__mem
        [0x100cU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v12 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v13 = vlSelf->pe_top__DOT__mem
        [0x100dU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v13 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v14 = vlSelf->pe_top__DOT__mem
        [0x100eU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v14 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v15 = vlSelf->pe_top__DOT__mem
        [0x100fU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v15 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v16 = vlSelf->pe_top__DOT__mem
        [0x1010U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v16 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v17 = vlSelf->pe_top__DOT__mem
        [0x1011U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v17 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v18 = vlSelf->pe_top__DOT__mem
        [0x1012U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v18 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v19 = vlSelf->pe_top__DOT__mem
        [0x1013U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v19 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v20 = vlSelf->pe_top__DOT__mem
        [0x1014U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v20 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v21 = vlSelf->pe_top__DOT__mem
        [0x1015U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v21 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v22 = vlSelf->pe_top__DOT__mem
        [0x1016U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v22 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v23 = vlSelf->pe_top__DOT__mem
        [0x1017U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v23 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v24 = vlSelf->pe_top__DOT__mem
        [0x1018U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v24 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v25 = vlSelf->pe_top__DOT__mem
        [0x1019U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v25 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v26 = vlSelf->pe_top__DOT__mem
        [0x101aU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v26 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v27 = vlSelf->pe_top__DOT__mem
        [0x101bU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v27 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v28 = vlSelf->pe_top__DOT__mem
        [0x101cU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v28 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v29 = vlSelf->pe_top__DOT__mem
        [0x101dU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v29 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v30 = vlSelf->pe_top__DOT__mem
        [0x101eU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v30 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v31 = vlSelf->pe_top__DOT__mem
        [0x101fU];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v31 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v32 = vlSelf->pe_top__DOT__mem
        [0x1020U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v32 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v33 = vlSelf->pe_top__DOT__mem
        [0x1021U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v33 = 0x20U;
    __Vdlyvval__pe_top__DOT__W_buffer__v34 = vlSelf->pe_top__DOT__mem
        [0x1022U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v34 = 0U;
    __Vdlyvval__pe_top__DOT__W_buffer__v35 = vlSelf->pe_top__DOT__mem
        [0x1023U];
    __Vdlyvlsb__pe_top__DOT__W_buffer__v35 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v0 = vlSelf->pe_top__DOT__mem
        [0x2000U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v0 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v1 = vlSelf->pe_top__DOT__mem
        [0x2001U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v1 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v2 = vlSelf->pe_top__DOT__mem
        [0x2002U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v2 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v3 = vlSelf->pe_top__DOT__mem
        [0x2003U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v3 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v4 = vlSelf->pe_top__DOT__mem
        [0x2004U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v4 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v5 = vlSelf->pe_top__DOT__mem
        [0x2005U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v5 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v6 = vlSelf->pe_top__DOT__mem
        [0x2006U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v6 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v7 = vlSelf->pe_top__DOT__mem
        [0x2007U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v7 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v8 = vlSelf->pe_top__DOT__mem
        [0x2008U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v8 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v9 = vlSelf->pe_top__DOT__mem
        [0x2009U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v9 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v10 = vlSelf->pe_top__DOT__mem
        [0x200aU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v10 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v11 = vlSelf->pe_top__DOT__mem
        [0x200bU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v11 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v12 = vlSelf->pe_top__DOT__mem
        [0x200cU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v12 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v13 = vlSelf->pe_top__DOT__mem
        [0x200dU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v13 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v14 = vlSelf->pe_top__DOT__mem
        [0x200eU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v14 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v15 = vlSelf->pe_top__DOT__mem
        [0x200fU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v15 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v16 = vlSelf->pe_top__DOT__mem
        [0x2010U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v16 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v17 = vlSelf->pe_top__DOT__mem
        [0x2011U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v17 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v18 = vlSelf->pe_top__DOT__mem
        [0x2012U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v18 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v19 = vlSelf->pe_top__DOT__mem
        [0x2013U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v19 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v20 = vlSelf->pe_top__DOT__mem
        [0x2014U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v20 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v21 = vlSelf->pe_top__DOT__mem
        [0x2015U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v21 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v22 = vlSelf->pe_top__DOT__mem
        [0x2016U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v22 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v23 = vlSelf->pe_top__DOT__mem
        [0x2017U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v23 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v24 = vlSelf->pe_top__DOT__mem
        [0x2018U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v24 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v25 = vlSelf->pe_top__DOT__mem
        [0x2019U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v25 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v26 = vlSelf->pe_top__DOT__mem
        [0x201aU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v26 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v27 = vlSelf->pe_top__DOT__mem
        [0x201bU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v27 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v28 = vlSelf->pe_top__DOT__mem
        [0x201cU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v28 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v29 = vlSelf->pe_top__DOT__mem
        [0x201dU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v29 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v30 = vlSelf->pe_top__DOT__mem
        [0x201eU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v30 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v31 = vlSelf->pe_top__DOT__mem
        [0x201fU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v31 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v32 = vlSelf->pe_top__DOT__mem
        [0x2020U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v32 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v33 = vlSelf->pe_top__DOT__mem
        [0x2021U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v33 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v34 = vlSelf->pe_top__DOT__mem
        [0x2022U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v34 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v35 = vlSelf->pe_top__DOT__mem
        [0x2023U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v35 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v36 = vlSelf->pe_top__DOT__mem
        [0x2024U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v36 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v37 = vlSelf->pe_top__DOT__mem
        [0x2025U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v37 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v38 = vlSelf->pe_top__DOT__mem
        [0x2026U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v38 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v39 = vlSelf->pe_top__DOT__mem
        [0x2027U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v39 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v40 = vlSelf->pe_top__DOT__mem
        [0x2028U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v40 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v41 = vlSelf->pe_top__DOT__mem
        [0x2029U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v41 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v42 = vlSelf->pe_top__DOT__mem
        [0x202aU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v42 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v43 = vlSelf->pe_top__DOT__mem
        [0x202bU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v43 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v44 = vlSelf->pe_top__DOT__mem
        [0x202cU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v44 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v45 = vlSelf->pe_top__DOT__mem
        [0x202dU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v45 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v46 = vlSelf->pe_top__DOT__mem
        [0x202eU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v46 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v47 = vlSelf->pe_top__DOT__mem
        [0x202fU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v47 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v48 = vlSelf->pe_top__DOT__mem
        [0x2030U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v48 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v49 = vlSelf->pe_top__DOT__mem
        [0x2031U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v49 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v50 = vlSelf->pe_top__DOT__mem
        [0x2032U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v50 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v51 = vlSelf->pe_top__DOT__mem
        [0x2033U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v51 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v52 = vlSelf->pe_top__DOT__mem
        [0x2034U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v52 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v53 = vlSelf->pe_top__DOT__mem
        [0x2035U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v53 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v54 = vlSelf->pe_top__DOT__mem
        [0x2036U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v54 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v55 = vlSelf->pe_top__DOT__mem
        [0x2037U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v55 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v56 = vlSelf->pe_top__DOT__mem
        [0x2038U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v56 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v57 = vlSelf->pe_top__DOT__mem
        [0x2039U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v57 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v58 = vlSelf->pe_top__DOT__mem
        [0x203aU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v58 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v59 = vlSelf->pe_top__DOT__mem
        [0x203bU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v59 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v60 = vlSelf->pe_top__DOT__mem
        [0x203cU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v60 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v61 = vlSelf->pe_top__DOT__mem
        [0x203dU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v61 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v62 = vlSelf->pe_top__DOT__mem
        [0x203eU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v62 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v63 = vlSelf->pe_top__DOT__mem
        [0x203fU];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v63 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v64 = vlSelf->pe_top__DOT__mem
        [0x2040U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v64 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v65 = vlSelf->pe_top__DOT__mem
        [0x2041U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v65 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v66 = vlSelf->pe_top__DOT__mem
        [0x2042U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v66 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v67 = vlSelf->pe_top__DOT__mem
        [0x2043U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v67 = 0x60U;
    __Vdlyvval__pe_top__DOT__X_buffer__v68 = vlSelf->pe_top__DOT__mem
        [0x2044U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v68 = 0U;
    __Vdlyvval__pe_top__DOT__X_buffer__v69 = vlSelf->pe_top__DOT__mem
        [0x2045U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v69 = 0x20U;
    __Vdlyvval__pe_top__DOT__X_buffer__v70 = vlSelf->pe_top__DOT__mem
        [0x2046U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v70 = 0x40U;
    __Vdlyvval__pe_top__DOT__X_buffer__v71 = vlSelf->pe_top__DOT__mem
        [0x2047U];
    __Vdlyvlsb__pe_top__DOT__X_buffer__v71 = 0x60U;
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v0), 
                    vlSelf->pe_top__DOT__W_buffer[0U], __Vdlyvval__pe_top__DOT__W_buffer__v0);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v1), 
                    vlSelf->pe_top__DOT__W_buffer[0U], __Vdlyvval__pe_top__DOT__W_buffer__v1);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v2), 
                    vlSelf->pe_top__DOT__W_buffer[1U], __Vdlyvval__pe_top__DOT__W_buffer__v2);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v3), 
                    vlSelf->pe_top__DOT__W_buffer[1U], __Vdlyvval__pe_top__DOT__W_buffer__v3);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v4), 
                    vlSelf->pe_top__DOT__W_buffer[2U], __Vdlyvval__pe_top__DOT__W_buffer__v4);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v5), 
                    vlSelf->pe_top__DOT__W_buffer[2U], __Vdlyvval__pe_top__DOT__W_buffer__v5);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v6), 
                    vlSelf->pe_top__DOT__W_buffer[3U], __Vdlyvval__pe_top__DOT__W_buffer__v6);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v7), 
                    vlSelf->pe_top__DOT__W_buffer[3U], __Vdlyvval__pe_top__DOT__W_buffer__v7);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v8), 
                    vlSelf->pe_top__DOT__W_buffer[4U], __Vdlyvval__pe_top__DOT__W_buffer__v8);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v9), 
                    vlSelf->pe_top__DOT__W_buffer[4U], __Vdlyvval__pe_top__DOT__W_buffer__v9);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v10), 
                    vlSelf->pe_top__DOT__W_buffer[5U], __Vdlyvval__pe_top__DOT__W_buffer__v10);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v11), 
                    vlSelf->pe_top__DOT__W_buffer[5U], __Vdlyvval__pe_top__DOT__W_buffer__v11);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v12), 
                    vlSelf->pe_top__DOT__W_buffer[6U], __Vdlyvval__pe_top__DOT__W_buffer__v12);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v13), 
                    vlSelf->pe_top__DOT__W_buffer[6U], __Vdlyvval__pe_top__DOT__W_buffer__v13);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v14), 
                    vlSelf->pe_top__DOT__W_buffer[7U], __Vdlyvval__pe_top__DOT__W_buffer__v14);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v15), 
                    vlSelf->pe_top__DOT__W_buffer[7U], __Vdlyvval__pe_top__DOT__W_buffer__v15);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v16), 
                    vlSelf->pe_top__DOT__W_buffer[8U], __Vdlyvval__pe_top__DOT__W_buffer__v16);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v17), 
                    vlSelf->pe_top__DOT__W_buffer[8U], __Vdlyvval__pe_top__DOT__W_buffer__v17);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v18), 
                    vlSelf->pe_top__DOT__W_buffer[9U], __Vdlyvval__pe_top__DOT__W_buffer__v18);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v19), 
                    vlSelf->pe_top__DOT__W_buffer[9U], __Vdlyvval__pe_top__DOT__W_buffer__v19);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v20), 
                    vlSelf->pe_top__DOT__W_buffer[0xaU], __Vdlyvval__pe_top__DOT__W_buffer__v20);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v21), 
                    vlSelf->pe_top__DOT__W_buffer[0xaU], __Vdlyvval__pe_top__DOT__W_buffer__v21);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v22), 
                    vlSelf->pe_top__DOT__W_buffer[0xbU], __Vdlyvval__pe_top__DOT__W_buffer__v22);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v23), 
                    vlSelf->pe_top__DOT__W_buffer[0xbU], __Vdlyvval__pe_top__DOT__W_buffer__v23);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v24), 
                    vlSelf->pe_top__DOT__W_buffer[0xcU], __Vdlyvval__pe_top__DOT__W_buffer__v24);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v25), 
                    vlSelf->pe_top__DOT__W_buffer[0xcU], __Vdlyvval__pe_top__DOT__W_buffer__v25);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v26), 
                    vlSelf->pe_top__DOT__W_buffer[0xdU], __Vdlyvval__pe_top__DOT__W_buffer__v26);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v27), 
                    vlSelf->pe_top__DOT__W_buffer[0xdU], __Vdlyvval__pe_top__DOT__W_buffer__v27);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v28), 
                    vlSelf->pe_top__DOT__W_buffer[0xeU], __Vdlyvval__pe_top__DOT__W_buffer__v28);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v29), 
                    vlSelf->pe_top__DOT__W_buffer[0xeU], __Vdlyvval__pe_top__DOT__W_buffer__v29);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v30), 
                    vlSelf->pe_top__DOT__W_buffer[0xfU], __Vdlyvval__pe_top__DOT__W_buffer__v30);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v31), 
                    vlSelf->pe_top__DOT__W_buffer[0xfU], __Vdlyvval__pe_top__DOT__W_buffer__v31);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v32), 
                    vlSelf->pe_top__DOT__W_buffer[0x10U], __Vdlyvval__pe_top__DOT__W_buffer__v32);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v33), 
                    vlSelf->pe_top__DOT__W_buffer[0x10U], __Vdlyvval__pe_top__DOT__W_buffer__v33);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v34), 
                    vlSelf->pe_top__DOT__W_buffer[0x11U], __Vdlyvval__pe_top__DOT__W_buffer__v34);
    VL_ASSIGNSEL_WI(256,32,(IData)(__Vdlyvlsb__pe_top__DOT__W_buffer__v35), 
                    vlSelf->pe_top__DOT__W_buffer[0x11U], __Vdlyvval__pe_top__DOT__W_buffer__v35);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v0), 
                    vlSelf->pe_top__DOT__X_buffer[0U], __Vdlyvval__pe_top__DOT__X_buffer__v0);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v1), 
                    vlSelf->pe_top__DOT__X_buffer[0U], __Vdlyvval__pe_top__DOT__X_buffer__v1);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v2), 
                    vlSelf->pe_top__DOT__X_buffer[0U], __Vdlyvval__pe_top__DOT__X_buffer__v2);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v3), 
                    vlSelf->pe_top__DOT__X_buffer[0U], __Vdlyvval__pe_top__DOT__X_buffer__v3);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v4), 
                    vlSelf->pe_top__DOT__X_buffer[1U], __Vdlyvval__pe_top__DOT__X_buffer__v4);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v5), 
                    vlSelf->pe_top__DOT__X_buffer[1U], __Vdlyvval__pe_top__DOT__X_buffer__v5);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v6), 
                    vlSelf->pe_top__DOT__X_buffer[1U], __Vdlyvval__pe_top__DOT__X_buffer__v6);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v7), 
                    vlSelf->pe_top__DOT__X_buffer[1U], __Vdlyvval__pe_top__DOT__X_buffer__v7);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v8), 
                    vlSelf->pe_top__DOT__X_buffer[2U], __Vdlyvval__pe_top__DOT__X_buffer__v8);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v9), 
                    vlSelf->pe_top__DOT__X_buffer[2U], __Vdlyvval__pe_top__DOT__X_buffer__v9);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v10), 
                    vlSelf->pe_top__DOT__X_buffer[2U], __Vdlyvval__pe_top__DOT__X_buffer__v10);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v11), 
                    vlSelf->pe_top__DOT__X_buffer[2U], __Vdlyvval__pe_top__DOT__X_buffer__v11);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v12), 
                    vlSelf->pe_top__DOT__X_buffer[3U], __Vdlyvval__pe_top__DOT__X_buffer__v12);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v13), 
                    vlSelf->pe_top__DOT__X_buffer[3U], __Vdlyvval__pe_top__DOT__X_buffer__v13);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v14), 
                    vlSelf->pe_top__DOT__X_buffer[3U], __Vdlyvval__pe_top__DOT__X_buffer__v14);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v15), 
                    vlSelf->pe_top__DOT__X_buffer[3U], __Vdlyvval__pe_top__DOT__X_buffer__v15);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v16), 
                    vlSelf->pe_top__DOT__X_buffer[4U], __Vdlyvval__pe_top__DOT__X_buffer__v16);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v17), 
                    vlSelf->pe_top__DOT__X_buffer[4U], __Vdlyvval__pe_top__DOT__X_buffer__v17);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v18), 
                    vlSelf->pe_top__DOT__X_buffer[4U], __Vdlyvval__pe_top__DOT__X_buffer__v18);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v19), 
                    vlSelf->pe_top__DOT__X_buffer[4U], __Vdlyvval__pe_top__DOT__X_buffer__v19);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v20), 
                    vlSelf->pe_top__DOT__X_buffer[5U], __Vdlyvval__pe_top__DOT__X_buffer__v20);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v21), 
                    vlSelf->pe_top__DOT__X_buffer[5U], __Vdlyvval__pe_top__DOT__X_buffer__v21);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v22), 
                    vlSelf->pe_top__DOT__X_buffer[5U], __Vdlyvval__pe_top__DOT__X_buffer__v22);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v23), 
                    vlSelf->pe_top__DOT__X_buffer[5U], __Vdlyvval__pe_top__DOT__X_buffer__v23);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v24), 
                    vlSelf->pe_top__DOT__X_buffer[6U], __Vdlyvval__pe_top__DOT__X_buffer__v24);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v25), 
                    vlSelf->pe_top__DOT__X_buffer[6U], __Vdlyvval__pe_top__DOT__X_buffer__v25);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v26), 
                    vlSelf->pe_top__DOT__X_buffer[6U], __Vdlyvval__pe_top__DOT__X_buffer__v26);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v27), 
                    vlSelf->pe_top__DOT__X_buffer[6U], __Vdlyvval__pe_top__DOT__X_buffer__v27);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v28), 
                    vlSelf->pe_top__DOT__X_buffer[7U], __Vdlyvval__pe_top__DOT__X_buffer__v28);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v29), 
                    vlSelf->pe_top__DOT__X_buffer[7U], __Vdlyvval__pe_top__DOT__X_buffer__v29);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v30), 
                    vlSelf->pe_top__DOT__X_buffer[7U], __Vdlyvval__pe_top__DOT__X_buffer__v30);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v31), 
                    vlSelf->pe_top__DOT__X_buffer[7U], __Vdlyvval__pe_top__DOT__X_buffer__v31);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v32), 
                    vlSelf->pe_top__DOT__X_buffer[8U], __Vdlyvval__pe_top__DOT__X_buffer__v32);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v33), 
                    vlSelf->pe_top__DOT__X_buffer[8U], __Vdlyvval__pe_top__DOT__X_buffer__v33);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v34), 
                    vlSelf->pe_top__DOT__X_buffer[8U], __Vdlyvval__pe_top__DOT__X_buffer__v34);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v35), 
                    vlSelf->pe_top__DOT__X_buffer[8U], __Vdlyvval__pe_top__DOT__X_buffer__v35);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v36), 
                    vlSelf->pe_top__DOT__X_buffer[9U], __Vdlyvval__pe_top__DOT__X_buffer__v36);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v37), 
                    vlSelf->pe_top__DOT__X_buffer[9U], __Vdlyvval__pe_top__DOT__X_buffer__v37);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v38), 
                    vlSelf->pe_top__DOT__X_buffer[9U], __Vdlyvval__pe_top__DOT__X_buffer__v38);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v39), 
                    vlSelf->pe_top__DOT__X_buffer[9U], __Vdlyvval__pe_top__DOT__X_buffer__v39);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v40), 
                    vlSelf->pe_top__DOT__X_buffer[0xaU], __Vdlyvval__pe_top__DOT__X_buffer__v40);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v41), 
                    vlSelf->pe_top__DOT__X_buffer[0xaU], __Vdlyvval__pe_top__DOT__X_buffer__v41);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v42), 
                    vlSelf->pe_top__DOT__X_buffer[0xaU], __Vdlyvval__pe_top__DOT__X_buffer__v42);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v43), 
                    vlSelf->pe_top__DOT__X_buffer[0xaU], __Vdlyvval__pe_top__DOT__X_buffer__v43);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v44), 
                    vlSelf->pe_top__DOT__X_buffer[0xbU], __Vdlyvval__pe_top__DOT__X_buffer__v44);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v45), 
                    vlSelf->pe_top__DOT__X_buffer[0xbU], __Vdlyvval__pe_top__DOT__X_buffer__v45);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v46), 
                    vlSelf->pe_top__DOT__X_buffer[0xbU], __Vdlyvval__pe_top__DOT__X_buffer__v46);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v47), 
                    vlSelf->pe_top__DOT__X_buffer[0xbU], __Vdlyvval__pe_top__DOT__X_buffer__v47);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v48), 
                    vlSelf->pe_top__DOT__X_buffer[0xcU], __Vdlyvval__pe_top__DOT__X_buffer__v48);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v49), 
                    vlSelf->pe_top__DOT__X_buffer[0xcU], __Vdlyvval__pe_top__DOT__X_buffer__v49);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v50), 
                    vlSelf->pe_top__DOT__X_buffer[0xcU], __Vdlyvval__pe_top__DOT__X_buffer__v50);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v51), 
                    vlSelf->pe_top__DOT__X_buffer[0xcU], __Vdlyvval__pe_top__DOT__X_buffer__v51);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v52), 
                    vlSelf->pe_top__DOT__X_buffer[0xdU], __Vdlyvval__pe_top__DOT__X_buffer__v52);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v53), 
                    vlSelf->pe_top__DOT__X_buffer[0xdU], __Vdlyvval__pe_top__DOT__X_buffer__v53);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v54), 
                    vlSelf->pe_top__DOT__X_buffer[0xdU], __Vdlyvval__pe_top__DOT__X_buffer__v54);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v55), 
                    vlSelf->pe_top__DOT__X_buffer[0xdU], __Vdlyvval__pe_top__DOT__X_buffer__v55);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v56), 
                    vlSelf->pe_top__DOT__X_buffer[0xeU], __Vdlyvval__pe_top__DOT__X_buffer__v56);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v57), 
                    vlSelf->pe_top__DOT__X_buffer[0xeU], __Vdlyvval__pe_top__DOT__X_buffer__v57);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v58), 
                    vlSelf->pe_top__DOT__X_buffer[0xeU], __Vdlyvval__pe_top__DOT__X_buffer__v58);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v59), 
                    vlSelf->pe_top__DOT__X_buffer[0xeU], __Vdlyvval__pe_top__DOT__X_buffer__v59);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v60), 
                    vlSelf->pe_top__DOT__X_buffer[0xfU], __Vdlyvval__pe_top__DOT__X_buffer__v60);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v61), 
                    vlSelf->pe_top__DOT__X_buffer[0xfU], __Vdlyvval__pe_top__DOT__X_buffer__v61);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v62), 
                    vlSelf->pe_top__DOT__X_buffer[0xfU], __Vdlyvval__pe_top__DOT__X_buffer__v62);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v63), 
                    vlSelf->pe_top__DOT__X_buffer[0xfU], __Vdlyvval__pe_top__DOT__X_buffer__v63);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v64), 
                    vlSelf->pe_top__DOT__X_buffer[0x10U], __Vdlyvval__pe_top__DOT__X_buffer__v64);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v65), 
                    vlSelf->pe_top__DOT__X_buffer[0x10U], __Vdlyvval__pe_top__DOT__X_buffer__v65);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v66), 
                    vlSelf->pe_top__DOT__X_buffer[0x10U], __Vdlyvval__pe_top__DOT__X_buffer__v66);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v67), 
                    vlSelf->pe_top__DOT__X_buffer[0x10U], __Vdlyvval__pe_top__DOT__X_buffer__v67);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v68), 
                    vlSelf->pe_top__DOT__X_buffer[0x11U], __Vdlyvval__pe_top__DOT__X_buffer__v68);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v69), 
                    vlSelf->pe_top__DOT__X_buffer[0x11U], __Vdlyvval__pe_top__DOT__X_buffer__v69);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v70), 
                    vlSelf->pe_top__DOT__X_buffer[0x11U], __Vdlyvval__pe_top__DOT__X_buffer__v70);
    VL_ASSIGNSEL_WI(768,32,(IData)(__Vdlyvlsb__pe_top__DOT__X_buffer__v71), 
                    vlSelf->pe_top__DOT__X_buffer[0x11U], __Vdlyvval__pe_top__DOT__X_buffer__v71);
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
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0;
    IData/*31:0*/ __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg;
    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = 0;
    CData/*0:0*/ __Vdlyvdim0__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvdim0__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    CData/*1:0*/ __Vdlyvdim1__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvdim1__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    CData/*1:0*/ __Vdlyvdim2__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvdim2__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    CData/*0:0*/ __Vdlyvdim3__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvdim3__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvval__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    CData/*0:0*/ __Vdlyvset__pe_top__DOT__im2col__DOT__weight_map__v0;
    __Vdlyvset__pe_top__DOT__im2col__DOT__weight_map__v0 = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__fn_w;
    __Vdly__pe_top__DOT__im2col__DOT__fn_w = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__fw_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fw_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__fh_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fh_cnt = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__ow_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ow_cnt = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__oh_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__ch_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0;
    CData/*0:0*/ __Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*0:0*/ __Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*0:0*/ __Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*0:0*/ __Vdlyvdim3__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim3__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*0:0*/ __Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__c_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__w_cnt = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__h_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__h_cnt = 0;
    // Body
    __Vdly__pe_top__DOT__im2col__DOT__h_cnt = vlSelf->pe_top__DOT__im2col__DOT__h_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__w_cnt = vlSelf->pe_top__DOT__im2col__DOT__w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__c_cnt = vlSelf->pe_top__DOT__im2col__DOT__c_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_cnt = vlSelf->pe_top__DOT__im2col__DOT__ch_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = vlSelf->pe_top__DOT__im2col__DOT__oh_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ow_cnt = vlSelf->pe_top__DOT__im2col__DOT__ow_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fh_cnt = vlSelf->pe_top__DOT__im2col__DOT__fh_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fw_cnt = vlSelf->pe_top__DOT__im2col__DOT__fw_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fn_w = vlSelf->pe_top__DOT__im2col__DOT__fn_w;
    __Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt = vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt = vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg;
    vlSelf->__Vdly__pe_top__DOT__im2col_done = vlSelf->pe_top__DOT__im2col_done;
    __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt = vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt = vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt;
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
                        [((2U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt))
                           ? (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt)
                           : 0U)][((2U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt))
                                    ? (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt)
                                    : 0U)][vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt];
                    __Vdly__pe_top__DOT__im2col__DOT__write_phase = 2U;
                } else if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase))) {
                    vlSelf->pe_top__DOT__mem_wr_en = 1U;
                    __Vdly__pe_top__DOT__im2col__DOT__write_phase = 3U;
                } else if (VL_UNLIKELY((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase)))) {
                    vlSelf->pe_top__DOT__mem_wr_en = 0U;
                    __Vdly__pe_top__DOT__im2col__DOT__write_phase = 1U;
                    VL_WRITEF("Write Weight Map: FN=%1#, FH=%1#, FW=%1#, CH=%1#, Data=%x,ADDR=%x\n",
                              1,vlSelf->pe_top__DOT__im2col__DOT__fn_s,
                              2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt),
                              2,vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt,
                              1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt),
                              32,vlSelf->pe_top__DOT__im2col__DOT__weight_map
                              [vlSelf->pe_top__DOT__im2col__DOT__fn_s]
                              [((2U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt))
                                 ? (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt)
                                 : 0U)][((2U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt))
                                          ? (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt)
                                          : 0U)][vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt],
                              32,vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                    if (vlSelf->pe_top__DOT__im2col__DOT__fn_s) {
                        __Vdly__pe_top__DOT__im2col__DOT__fn_s = 0U;
                        if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt))) {
                            __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt = 0U;
                            if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt))) {
                                __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt = 0U;
                                if (vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt) {
                                    __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0U;
                                    vlSelf->__Vdly__pe_top__DOT__im2col_done = 1U;
                                    vlSelf->pe_top__DOT__mem_wr_en = 0U;
                                    __Vdly__pe_top__DOT__im2col__DOT__state = 5U;
                                } else {
                                    __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt 
                                        = (1U & ((IData)(1U) 
                                                 + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt)));
                                    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                        = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                }
                            } else {
                                __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt 
                                    = (3U & ((IData)(1U) 
                                             + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt)));
                                __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                    = ((IData)(1U) 
                                       + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                            }
                        } else {
                            __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt 
                                = (3U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt)));
                            __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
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
                vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_haae88ade__0 
                    = vlSelf->pe_top__DOT__data_rd;
                if (VL_LIKELY(((2U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt)) 
                               & (2U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt))))) {
                    __Vdlyvval__pe_top__DOT__im2col__DOT__weight_map__v0 
                        = vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_haae88ade__0;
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
                          2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt),
                          2,vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt,
                          1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt),
                          32,vlSelf->pe_top__DOT__data_rd);
                if (vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt) {
                    __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = 0U;
                    if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt))) {
                        __Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt = 0U;
                        if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt))) {
                            __Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt = 0U;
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
                        } else {
                            __Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt 
                                = (3U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt)));
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                        }
                    } else {
                        __Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt 
                            = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt)));
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                    }
                } else {
                    __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt 
                        = (1U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt)));
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                        = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                }
            } else if ((1U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase))) {
                vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h 
                    = (((IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt) 
                        + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt)) 
                       - (IData)(1U));
                vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w 
                    = (((IData)(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt) 
                        + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt)) 
                       - (IData)(1U));
                vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val 
                    = ((((VL_LTES_III(32, 0U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h) 
                          & VL_GTS_III(32, 2U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h)) 
                         & VL_LTES_III(32, 0U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w)) 
                        & VL_GTS_III(32, 2U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w))
                        ? vlSelf->pe_top__DOT__im2col__DOT__feature_map
                       [((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_s)) 
                         & (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_s))]
                       [(1U & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h)]
                       [(1U & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w)]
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
                          1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt),
                          1,vlSelf->pe_top__DOT__im2col__DOT__ow_cnt,
                          2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),
                          2,vlSelf->pe_top__DOT__im2col__DOT__fw_cnt,
                          1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt),
                          32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h,
                          32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w,
                          32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val,
                          32,vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt))) {
                    __Vdly__pe_top__DOT__im2col__DOT__fw_cnt = 0U;
                    if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt))) {
                        __Vdly__pe_top__DOT__im2col__DOT__fh_cnt = 0U;
                        if (vlSelf->pe_top__DOT__im2col__DOT__ow_cnt) {
                            __Vdly__pe_top__DOT__im2col__DOT__ow_cnt = 0U;
                            if (vlSelf->pe_top__DOT__im2col__DOT__oh_cnt) {
                                __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0U;
                                if (vlSelf->pe_top__DOT__im2col__DOT__ch_cnt) {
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
                                        = (1U & ((IData)(1U) 
                                                 + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt)));
                                    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                        = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                }
                            } else {
                                __Vdly__pe_top__DOT__im2col__DOT__oh_cnt 
                                    = (1U & ((IData)(1U) 
                                             + (IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt)));
                                __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                    = ((IData)(1U) 
                                       + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                            }
                        } else {
                            __Vdly__pe_top__DOT__im2col__DOT__ow_cnt 
                                = (1U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt)));
                            __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                        }
                    } else {
                        __Vdly__pe_top__DOT__im2col__DOT__fh_cnt 
                            = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt)));
                        __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                    }
                } else {
                    __Vdly__pe_top__DOT__im2col__DOT__fw_cnt 
                        = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt)));
                    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                        = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                }
            }
        } else if (VL_UNLIKELY((1U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state)))) {
            vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_h2ac679e3__0 
                = vlSelf->pe_top__DOT__data_rd;
            if (VL_LIKELY((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_cnt)))) {
                __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0 
                    = vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_h2ac679e3__0;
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
                      1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt),
                      1,vlSelf->pe_top__DOT__im2col__DOT__w_cnt,
                      1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt),
                      32,vlSelf->pe_top__DOT__data_rd);
            if (vlSelf->pe_top__DOT__im2col__DOT__c_cnt) {
                __Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0U;
                if (vlSelf->pe_top__DOT__im2col__DOT__w_cnt) {
                    __Vdly__pe_top__DOT__im2col__DOT__w_cnt = 0U;
                    if (vlSelf->pe_top__DOT__im2col__DOT__h_cnt) {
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
                            = (1U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt)));
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                    }
                } else {
                    __Vdly__pe_top__DOT__im2col__DOT__w_cnt 
                        = (1U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__w_cnt)));
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                        = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                }
            } else {
                __Vdly__pe_top__DOT__im2col__DOT__c_cnt 
                    = (1U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt)));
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
        __Vdly__pe_top__DOT__im2col__DOT__w_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__n_s = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__ow_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fh_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fn_w = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = 0x2000U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fw_cnt = 0U;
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
    vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt = __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt = __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt = __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg = __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg;
    vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt = __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt = __Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt = __Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fn_w = __Vdly__pe_top__DOT__im2col__DOT__fn_w;
    vlSelf->pe_top__DOT__im2col__DOT__fw_cnt = __Vdly__pe_top__DOT__im2col__DOT__fw_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fh_cnt = __Vdly__pe_top__DOT__im2col__DOT__fh_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ow_cnt = __Vdly__pe_top__DOT__im2col__DOT__ow_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__oh_cnt = __Vdly__pe_top__DOT__im2col__DOT__oh_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ch_cnt = __Vdly__pe_top__DOT__im2col__DOT__ch_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__c_cnt = __Vdly__pe_top__DOT__im2col__DOT__c_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__w_cnt = __Vdly__pe_top__DOT__im2col__DOT__w_cnt;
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
            vlSelf->pe_top__DOT__ph = 0x12U;
            VL_WRITEF("im2col[0][0] = %0x\n",32,vlSelf->pe_top__DOT__mem
                      [0x2000U]);
            vlSelf->__Vdly__pe_top__DOT__state = 2U;
            VL_WRITEF("im2col[0][1] = %0x\nim2col[0][2] = %0x\nim2col[0][3] = %0x\nim2col[1][0] = %0x\nim2col[1][1] = %0x\nim2col[1][2] = %0x\nim2col[1][3] = %0x\nim2col[2][0] = %0x\nim2col[2][1] = %0x\nim2col[2][2] = %0x\nim2col[2][3] = %0x\nim2col[3][0] = %0x\nim2col[3][1] = %0x\nim2col[3][2] = %0x\nim2col[3][3] = %0x\nim2col[4][0] = %0x\nim2col[4][1] = %0x\nim2col[4][2] = %0x\nim2col[4][3] = %0x\nim2col[5][0] = %0x\nim2col[5][1] = %0x\nim2col[5][2] = %0x\nim2col[5][3] = %0x\nim2col[6][0] = %0x\nim2col[6][1] = %0x\nim2col[6][2] = %0x\n",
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
                      32,vlSelf->pe_top__DOT__mem[0x200cU],
                      32,vlSelf->pe_top__DOT__mem[0x200dU],
                      32,vlSelf->pe_top__DOT__mem[0x200eU],
                      32,vlSelf->pe_top__DOT__mem[0x200fU],
                      32,vlSelf->pe_top__DOT__mem[0x2010U],
                      32,vlSelf->pe_top__DOT__mem[0x2011U],
                      32,vlSelf->pe_top__DOT__mem[0x2012U],
                      32,vlSelf->pe_top__DOT__mem[0x2013U],
                      32,vlSelf->pe_top__DOT__mem[0x2014U],
                      32,vlSelf->pe_top__DOT__mem[0x2015U],
                      32,vlSelf->pe_top__DOT__mem[0x2016U],
                      32,vlSelf->pe_top__DOT__mem[0x2017U],
                      32,vlSelf->pe_top__DOT__mem[0x2018U],
                      32,vlSelf->pe_top__DOT__mem[0x2019U],
                      32,vlSelf->pe_top__DOT__mem[0x201aU]);
            VL_WRITEF("im2col[6][3] = %0x\nim2col[7][0] = %0x\nim2col[7][1] = %0x\nim2col[7][2] = %0x\nim2col[7][3] = %0x\nim2col[8][0] = %0x\nim2col[8][1] = %0x\nim2col[8][2] = %0x\nim2col[8][3] = %0x\nim2col[9][0] = %0x\nim2col[9][1] = %0x\nim2col[9][2] = %0x\nim2col[9][3] = %0x\nim2col[10][0] = %0x\nim2col[10][1] = %0x\nim2col[10][2] = %0x\nim2col[10][3] = %0x\nim2col[11][0] = %0x\nim2col[11][1] = %0x\nim2col[11][2] = %0x\nim2col[11][3] = %0x\nim2col[12][0] = %0x\nim2col[12][1] = %0x\nim2col[12][2] = %0x\nim2col[12][3] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x201bU],
                      32,vlSelf->pe_top__DOT__mem[0x201cU],
                      32,vlSelf->pe_top__DOT__mem[0x201dU],
                      32,vlSelf->pe_top__DOT__mem[0x201eU],
                      32,vlSelf->pe_top__DOT__mem[0x201fU],
                      32,vlSelf->pe_top__DOT__mem[0x2020U],
                      32,vlSelf->pe_top__DOT__mem[0x2021U],
                      32,vlSelf->pe_top__DOT__mem[0x2022U],
                      32,vlSelf->pe_top__DOT__mem[0x2023U],
                      32,vlSelf->pe_top__DOT__mem[0x2024U],
                      32,vlSelf->pe_top__DOT__mem[0x2025U],
                      32,vlSelf->pe_top__DOT__mem[0x2026U],
                      32,vlSelf->pe_top__DOT__mem[0x2027U],
                      32,vlSelf->pe_top__DOT__mem[0x2028U],
                      32,vlSelf->pe_top__DOT__mem[0x2029U],
                      32,vlSelf->pe_top__DOT__mem[0x202aU],
                      32,vlSelf->pe_top__DOT__mem[0x202bU],
                      32,vlSelf->pe_top__DOT__mem[0x202cU],
                      32,vlSelf->pe_top__DOT__mem[0x202dU],
                      32,vlSelf->pe_top__DOT__mem[0x202eU],
                      32,vlSelf->pe_top__DOT__mem[0x202fU],
                      32,vlSelf->pe_top__DOT__mem[0x2030U],
                      32,vlSelf->pe_top__DOT__mem[0x2031U],
                      32,vlSelf->pe_top__DOT__mem[0x2032U],
                      32,vlSelf->pe_top__DOT__mem[0x2033U]);
            VL_WRITEF("im2col[13][0] = %0x\nim2col[13][1] = %0x\nim2col[13][2] = %0x\nim2col[13][3] = %0x\nim2col[14][0] = %0x\nim2col[14][1] = %0x\nim2col[14][2] = %0x\nim2col[14][3] = %0x\nim2col[15][0] = %0x\nim2col[15][1] = %0x\nim2col[15][2] = %0x\nim2col[15][3] = %0x\nim2col[16][0] = %0x\nim2col[16][1] = %0x\nim2col[16][2] = %0x\nim2col[16][3] = %0x\nim2col[17][0] = %0x\nim2col[17][1] = %0x\nim2col[17][2] = %0x\nim2col[17][3] = %0x\nCompleted writing weight. Dumping contents:\nweight[0][0] = %0x\nweight[0][1] = %0x\nweight[1][0] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x2034U],
                      32,vlSelf->pe_top__DOT__mem[0x2035U],
                      32,vlSelf->pe_top__DOT__mem[0x2036U],
                      32,vlSelf->pe_top__DOT__mem[0x2037U],
                      32,vlSelf->pe_top__DOT__mem[0x2038U],
                      32,vlSelf->pe_top__DOT__mem[0x2039U],
                      32,vlSelf->pe_top__DOT__mem[0x203aU],
                      32,vlSelf->pe_top__DOT__mem[0x203bU],
                      32,vlSelf->pe_top__DOT__mem[0x203cU],
                      32,vlSelf->pe_top__DOT__mem[0x203dU],
                      32,vlSelf->pe_top__DOT__mem[0x203eU],
                      32,vlSelf->pe_top__DOT__mem[0x203fU],
                      32,vlSelf->pe_top__DOT__mem[0x2040U],
                      32,vlSelf->pe_top__DOT__mem[0x2041U],
                      32,vlSelf->pe_top__DOT__mem[0x2042U],
                      32,vlSelf->pe_top__DOT__mem[0x2043U],
                      32,vlSelf->pe_top__DOT__mem[0x2044U],
                      32,vlSelf->pe_top__DOT__mem[0x2045U],
                      32,vlSelf->pe_top__DOT__mem[0x2046U],
                      32,vlSelf->pe_top__DOT__mem[0x2047U],
                      32,vlSelf->pe_top__DOT__mem[0x1000U],
                      32,vlSelf->pe_top__DOT__mem[0x1001U],
                      32,vlSelf->pe_top__DOT__mem[0x1002U]);
            VL_WRITEF("weight[1][1] = %0x\nweight[2][0] = %0x\nweight[2][1] = %0x\nweight[3][0] = %0x\nweight[3][1] = %0x\nweight[4][0] = %0x\nweight[4][1] = %0x\nweight[5][0] = %0x\nweight[5][1] = %0x\nweight[6][0] = %0x\nweight[6][1] = %0x\nweight[7][0] = %0x\nweight[7][1] = %0x\nweight[8][0] = %0x\nweight[8][1] = %0x\nweight[9][0] = %0x\nweight[9][1] = %0x\nweight[10][0] = %0x\nweight[10][1] = %0x\nweight[11][0] = %0x\nweight[11][1] = %0x\nweight[12][0] = %0x\nweight[12][1] = %0x\nweight[13][0] = %0x\nweight[13][1] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x1003U],
                      32,vlSelf->pe_top__DOT__mem[0x1004U],
                      32,vlSelf->pe_top__DOT__mem[0x1005U],
                      32,vlSelf->pe_top__DOT__mem[0x1006U],
                      32,vlSelf->pe_top__DOT__mem[0x1007U],
                      32,vlSelf->pe_top__DOT__mem[0x1008U],
                      32,vlSelf->pe_top__DOT__mem[0x1009U],
                      32,vlSelf->pe_top__DOT__mem[0x100aU],
                      32,vlSelf->pe_top__DOT__mem[0x100bU],
                      32,vlSelf->pe_top__DOT__mem[0x100cU],
                      32,vlSelf->pe_top__DOT__mem[0x100dU],
                      32,vlSelf->pe_top__DOT__mem[0x100eU],
                      32,vlSelf->pe_top__DOT__mem[0x100fU],
                      32,vlSelf->pe_top__DOT__mem[0x1010U],
                      32,vlSelf->pe_top__DOT__mem[0x1011U],
                      32,vlSelf->pe_top__DOT__mem[0x1012U],
                      32,vlSelf->pe_top__DOT__mem[0x1013U],
                      32,vlSelf->pe_top__DOT__mem[0x1014U],
                      32,vlSelf->pe_top__DOT__mem[0x1015U],
                      32,vlSelf->pe_top__DOT__mem[0x1016U],
                      32,vlSelf->pe_top__DOT__mem[0x1017U],
                      32,vlSelf->pe_top__DOT__mem[0x1018U],
                      32,vlSelf->pe_top__DOT__mem[0x1019U],
                      32,vlSelf->pe_top__DOT__mem[0x101aU],
                      32,vlSelf->pe_top__DOT__mem[0x101bU]);
            VL_WRITEF("weight[14][0] = %0x\nweight[14][1] = %0x\nweight[15][0] = %0x\nweight[15][1] = %0x\nweight[16][0] = %0x\nweight[16][1] = %0x\nweight[17][0] = %0x\nweight[17][1] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x101cU],
                      32,vlSelf->pe_top__DOT__mem[0x101dU],
                      32,vlSelf->pe_top__DOT__mem[0x101eU],
                      32,vlSelf->pe_top__DOT__mem[0x101fU],
                      32,vlSelf->pe_top__DOT__mem[0x1020U],
                      32,vlSelf->pe_top__DOT__mem[0x1021U],
                      32,vlSelf->pe_top__DOT__mem[0x1022U],
                      32,vlSelf->pe_top__DOT__mem[0x1023U]);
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

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__5(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__5\n"); );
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
    if (vlSelf->__VnbaTriggered.at(2U)) {
        Vtop___024root___nba_sequent__TOP__1(vlSelf);
        vlSelf->__Vm_traceActivity[1U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(1U)) {
        Vtop___024root___nba_sequent__TOP__2(vlSelf);
        vlSelf->__Vm_traceActivity[2U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(3U)) {
        Vtop___024root___nba_sequent__TOP__3(vlSelf);
        vlSelf->__Vm_traceActivity[3U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(0U)) {
        Vtop___024root___nba_sequent__TOP__4(vlSelf);
        vlSelf->__Vm_traceActivity[4U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(3U)) {
        Vtop___024root___nba_sequent__TOP__5(vlSelf);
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
