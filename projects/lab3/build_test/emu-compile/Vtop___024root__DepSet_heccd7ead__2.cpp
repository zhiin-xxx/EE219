// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Design implementation internals
// See Vtop.h for the primary calling header

#include "verilated.h"

#include "Vtop___024root.h"

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__7(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__7\n"); );
    // Body
    if ((0U == (IData)(vlSelf->pe_top__DOT__state))) {
        vlSelf->__Vdly__pe_top__DOT__rst_im2col = 0U;
        vlSelf->pe_top__DOT__rst_systolic = 0U;
        vlSelf->__Vdly__pe_top__DOT__state = ((IData)(vlSelf->pe_top__DOT__rst_n)
                                               ? 1U
                                               : 0U);
    } else if ((1U == (IData)(vlSelf->pe_top__DOT__state))) {
        vlSelf->__Vdly__pe_top__DOT__rst_im2col = 1U;
        vlSelf->pe_top__DOT__rst_systolic = 0U;
        if (VL_UNLIKELY(vlSelf->pe_top__DOT__im2col_done)) {
            VL_WRITEF("Completed writing im2col. Dumping contents:\n");
            vlSelf->pe_top__DOT__ph = 0U;
            while (VL_GTS_III(32, 0x48U, vlSelf->pe_top__DOT__ph)) {
                VL_WRITEF("im2col[%0d][0] = %0x\nim2col[%0d][1] = %0x\nim2col[%0d][2] = %0x\nim2col[%0d][3] = %0x\nim2col[%0d][4] = %0x\nim2col[%0d][5] = %0x\nim2col[%0d][6] = %0x\nim2col[%0d][7] = %0x\nim2col[%0d][8] = %0x\nim2col[%0d][9] = %0x\nim2col[%0d][10] = %0x\nim2col[%0d][11] = %0x\nim2col[%0d][12] = %0x\nim2col[%0d][13] = %0x\nim2col[%0d][14] = %0x\nim2col[%0d][15] = %0x\nim2col[%0d][16] = %0x\nim2col[%0d][17] = %0x\nim2col[%0d][18] = %0x\nim2col[%0d][19] = %0x\n",
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2000U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2000U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2001U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2001U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2002U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2002U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2003U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2003U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2004U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2004U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2005U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2005U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2006U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2006U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2007U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2007U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2008U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2008U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2009U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2009U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x200aU) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x200aU) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x200bU) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x200bU) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x200cU) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x200cU) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x200dU) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x200dU) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x200eU) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x200eU) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x200fU) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x200fU) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2010U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2010U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2011U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2011U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2012U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2012U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x2013U) 
                                              + ((IData)(0x14U) 
                                                 * vlSelf->pe_top__DOT__ph))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x2013U) 
                                           + ((IData)(0x14U) 
                                              * vlSelf->pe_top__DOT__ph)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__1));
                vlSelf->pe_top__DOT__pc = 0x14U;
                vlSelf->pe_top__DOT__ph = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__ph);
            }
            vlSelf->__Vdly__pe_top__DOT__state = 2U;
            VL_WRITEF("Completed writing weight. Dumping contents:\n");
            vlSelf->pe_top__DOT__ph = 0U;
            while (VL_GTS_III(32, 0x48U, vlSelf->pe_top__DOT__ph)) {
                VL_WRITEF("weight[%0d][0] = %0x\nweight[%0d][1] = %0x\nweight[%0d][2] = %0x\nweight[%0d][3] = %0x\n",
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x1000U) 
                                              + (vlSelf->pe_top__DOT__ph 
                                                 << 2U))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x1000U) 
                                           + (vlSelf->pe_top__DOT__ph 
                                              << 2U)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__2),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x1001U) 
                                              + (vlSelf->pe_top__DOT__ph 
                                                 << 2U))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x1001U) 
                                           + (vlSelf->pe_top__DOT__ph 
                                              << 2U)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__2),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x1002U) 
                                              + (vlSelf->pe_top__DOT__ph 
                                                 << 2U))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x1002U) 
                                           + (vlSelf->pe_top__DOT__ph 
                                              << 2U)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__2),
                          32,vlSelf->pe_top__DOT__ph,
                          32,((0x4fffU >= (0x7fffU 
                                           & ((IData)(0x1003U) 
                                              + (vlSelf->pe_top__DOT__ph 
                                                 << 2U))))
                               ? vlSelf->pe_top__DOT__mem
                              [(0x7fffU & ((IData)(0x1003U) 
                                           + (vlSelf->pe_top__DOT__ph 
                                              << 2U)))]
                               : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__2));
                vlSelf->pe_top__DOT__pc = 4U;
                vlSelf->pe_top__DOT__ph = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__ph);
            }
        } else {
            vlSelf->__Vdly__pe_top__DOT__state = 1U;
        }
    } else if ((2U == (IData)(vlSelf->pe_top__DOT__state))) {
        vlSelf->__Vdly__pe_top__DOT__rst_im2col = 0U;
        vlSelf->pe_top__DOT__rst_systolic = 1U;
        if (VL_UNLIKELY(vlSelf->pe_top__DOT__systolic_done)) {
            vlSelf->pe_top__DOT__m = 0U;
            vlSelf->__Vdly__pe_top__DOT__state = 0U;
            while ((0x5000U > vlSelf->pe_top__DOT__m)) {
                VL_FWRITEF(vlSelf->pe_top__DOT__fd,"%08x\n",
                           32,((0x4fffU >= (0x7fffU 
                                            & vlSelf->pe_top__DOT__m))
                                ? vlSelf->pe_top__DOT__mem
                               [(0x7fffU & vlSelf->pe_top__DOT__m)]
                                : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3));
                vlSelf->pe_top__DOT__m = ((IData)(1U) 
                                          + vlSelf->pe_top__DOT__m);
            }
            VL_FCLOSE_I(vlSelf->pe_top__DOT__fd); vlSelf->pe_top__DOT__fd = 0;
        } else {
            vlSelf->__Vdly__pe_top__DOT__state = 2U;
        }
    }
    vlSelf->pe_top__DOT__state = vlSelf->__Vdly__pe_top__DOT__state;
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

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__8(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__8\n"); );
    // Body
    vlSelf->pe_top__DOT__systolic_done = vlSelf->__Vdly__pe_top__DOT__systolic_done;
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__9(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__9\n"); );
    // Init
    CData/*0:0*/ __Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*2:0*/ __Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*1:0*/ __Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*2:0*/ __Vdlyvdim3__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim3__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    IData/*31:0*/ __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    // Body
    if (vlSelf->pe_top__DOT__rst_im2col) {
        if ((4U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state))) {
            if ((2U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state))) {
                if ((1U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state))) {
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                        = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state = 3U;
                    vlSelf->pe_top__DOT__im2col_done = 1U;
                    vlSelf->pe_top__DOT__mem_wr_en = 0U;
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state = 5U;
                }
            }
        } else if ((2U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state))) {
            if ((1U & (~ (IData)(vlSelf->pe_top__DOT__im2col__DOT__state)))) {
                if ((1U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase))) {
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
                              & VL_GTS_III(32, 5U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h)) 
                             & VL_LTES_III(32, 0U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w)) 
                            & VL_GTS_III(32, 4U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w))
                            ? vlSelf->pe_top__DOT__im2col__DOT__feature_map
                           [((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_s)) 
                             & (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_s))]
                           [((4U >= (7U & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h))
                              ? (7U & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h)
                              : 0U)][(3U & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w)]
                           [vlSelf->pe_top__DOT__im2col__DOT__ch_cnt]
                            : 0U);
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase = 2U;
                    vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg 
                        = vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val;
                } else if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase))) {
                    vlSelf->pe_top__DOT__mem_wr_en = 1U;
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase = 3U;
                } else if (VL_UNLIKELY((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase)))) {
                    vlSelf->pe_top__DOT__mem_wr_en = 0U;
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase = 1U;
                    VL_WRITEF("Write Im2Col: N=%1#, OH=%1#, OW=%1#, FH=%1#, FW=%1#, CH=%1#, SrcH=%11d, SrcW=%11d, Data=%x,ADDR=%x\n",
                              1,vlSelf->pe_top__DOT__im2col__DOT__n_s,
                              3,(IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt),
                              2,vlSelf->pe_top__DOT__im2col__DOT__ow_cnt,
                              2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),
                              2,vlSelf->pe_top__DOT__im2col__DOT__fw_cnt,
                              3,(IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt),
                              32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h,
                              32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w,
                              32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val,
                              32,vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                    if ((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt))) {
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ow_cnt = 0U;
                        if ((4U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt))) {
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0U;
                            if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt))) {
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_cnt = 0U;
                                if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt))) {
                                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_cnt = 0U;
                                    if ((7U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt))) {
                                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0U;
                                        if (vlSelf->pe_top__DOT__im2col__DOT__n_s) {
                                            vlSelf->pe_top__DOT__im2col__DOT__n_s 
                                                = (1U 
                                                   & ((IData)(1U) 
                                                      + (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_s)));
                                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                                = ((IData)(1U) 
                                                   + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                        } else {
                                            vlSelf->pe_top__DOT__im2col__DOT__n_s = 0U;
                                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state = 7U;
                                            vlSelf->pe_top__DOT__mem_wr_en = 0U;
                                        }
                                    } else {
                                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_cnt 
                                            = (7U & 
                                               ((IData)(1U) 
                                                + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt)));
                                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                            = ((IData)(1U) 
                                               + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                    }
                                } else {
                                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_cnt 
                                        = (3U & ((IData)(1U) 
                                                 + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt)));
                                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                        = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                }
                            } else {
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_cnt 
                                    = (3U & ((IData)(1U) 
                                             + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt)));
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                    = ((IData)(1U) 
                                       + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                            }
                        } else {
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__oh_cnt 
                                = (7U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt)));
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                        }
                    } else {
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ow_cnt 
                            = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt)));
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                    }
                }
            }
        } else if (VL_UNLIKELY((1U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state)))) {
            vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_h11d86a86__0 
                = vlSelf->pe_top__DOT__data_rd;
            if (VL_LIKELY(((4U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt)) 
                           & (0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_cnt))))) {
                __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0 
                    = vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_h11d86a86__0;
                vlSelf->__Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0 = 1U;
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
                      3,(IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt),
                      2,vlSelf->pe_top__DOT__im2col__DOT__w_cnt,
                      3,(IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt),
                      32,vlSelf->pe_top__DOT__data_rd);
            if ((7U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt))) {
                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0U;
                if ((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__w_cnt))) {
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__w_cnt = 0U;
                    if ((4U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt))) {
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__h_cnt = 0U;
                        if (vlSelf->pe_top__DOT__im2col__DOT__n_cnt) {
                            vlSelf->pe_top__DOT__im2col__DOT__n_cnt 
                                = (1U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_cnt)));
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                        } else {
                            vlSelf->pe_top__DOT__im2col__DOT__n_cnt = 0U;
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg = 0x1000U;
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state = 2U;
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase = 1U;
                        }
                    } else {
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__h_cnt 
                            = (7U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt)));
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                    }
                } else {
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__w_cnt 
                        = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__w_cnt)));
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                        = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                }
            } else {
                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__c_cnt 
                    = (7U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt)));
                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                    = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
            }
        } else {
            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state = 1U;
        }
    } else {
        vlSelf->pe_top__DOT__im2col__DOT__n_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__h_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__w_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__n_s = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = 0x2000U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ow_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fn_w = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fn_s = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state = 0U;
        vlSelf->pe_top__DOT__im2col_done = 0U;
        vlSelf->pe_top__DOT__mem_wr_en = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg = 0U;
    }
    vlSelf->pe_top__DOT__im2col__DOT__state = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state;
    vlSelf->pe_top__DOT__im2col__DOT__write_phase = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase;
    vlSelf->pe_top__DOT__im2col__DOT__ow_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ow_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__oh_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__oh_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fw_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fh_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ch_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg;
    vlSelf->pe_top__DOT__im2col__DOT__c_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__c_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__w_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__h_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__h_cnt;
    if (vlSelf->__Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0) {
        vlSelf->pe_top__DOT__im2col__DOT__feature_map[__Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0][__Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0][__Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0][__Vdlyvdim3__pe_top__DOT__im2col__DOT__feature_map__v0] 
            = __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0;
    }
}

VL_INLINE_OPT void Vtop___024root___nba_comb__TOP__0(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_comb__TOP__0\n"); );
    // Body
    if (vlSelf->pe_top__DOT__rst_systolic) {
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [1U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [1U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [1U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [1U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [1U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [1U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [1U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [1U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [2U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [1U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [2U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [1U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [2U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [1U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [2U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [1U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [2U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [1U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [2U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [1U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [2U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [1U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [2U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [3U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [2U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [3U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [2U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [3U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [2U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [3U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [2U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [3U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [2U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [3U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [2U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [3U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [2U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [3U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [4U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [3U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [4U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [3U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [4U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [3U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [4U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [3U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [4U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [3U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [4U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [3U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [4U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [3U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [4U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [5U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [4U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [5U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [4U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [5U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [4U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [5U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [4U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [5U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [4U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [5U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [4U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [5U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [4U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [5U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [6U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [5U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [6U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [5U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [6U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [5U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [6U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [5U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [6U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [5U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [6U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [5U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [6U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [5U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [6U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [7U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [6U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [7U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [6U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [7U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [6U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [7U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [6U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [7U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [6U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [7U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [6U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [7U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [6U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [7U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [8U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [7U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [8U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [7U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [8U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [7U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [8U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [7U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [8U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [7U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [8U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [7U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [8U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [7U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [8U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [9U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [8U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [9U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [8U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [9U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [8U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [9U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [8U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [9U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [8U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [9U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [8U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [9U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [8U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [9U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xaU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [9U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xaU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [9U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xaU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [9U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xaU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [9U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xaU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [9U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xaU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [9U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xaU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [9U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xaU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xbU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xaU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xbU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xaU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xbU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xaU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xbU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xaU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xbU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xaU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xbU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xaU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xbU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xaU][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xbU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xcU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xbU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xcU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xbU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xcU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xbU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xcU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xbU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xcU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xbU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xcU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xbU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xcU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xbU][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xcU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xdU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xcU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xdU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xcU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xdU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xcU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xdU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xcU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xdU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xcU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xdU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xcU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xdU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xcU][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xdU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xeU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xdU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xeU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xdU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xeU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xdU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xeU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xdU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xeU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xdU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xeU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xdU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xeU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xdU][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xeU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xfU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xeU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xfU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xeU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xfU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xeU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xfU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xeU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xfU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xeU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xfU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xeU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0xfU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xeU][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xfU][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x10U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xfU][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x10U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xfU][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x10U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xfU][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x10U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xfU][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x10U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xfU][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x10U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xfU][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x10U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0xfU][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x10U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x11U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x10U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x11U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x10U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x11U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x10U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x11U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x10U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x11U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x10U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x11U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x10U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x11U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x10U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x11U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x12U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x11U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x12U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x11U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x12U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x11U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x12U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x11U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x12U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x11U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x12U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x11U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x12U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x11U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x12U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x13U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x12U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x13U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x12U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x13U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x12U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x13U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x12U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x13U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x12U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x13U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x12U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x13U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x12U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x13U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x14U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x13U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x14U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x13U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x14U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x13U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x14U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x13U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x14U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x13U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x14U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x13U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x14U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x13U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x14U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x15U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x14U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x15U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x14U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x15U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x14U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x15U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x14U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x15U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x14U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x15U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x14U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x15U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x14U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x15U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x16U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x15U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x16U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x15U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x16U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x15U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x16U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x15U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x16U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x15U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x16U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x15U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x16U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x15U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x16U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x17U][0U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x16U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x17U][1U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x16U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x17U][2U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x16U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x17U][3U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x16U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x17U][4U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x16U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x17U][5U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x16U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__x_out_arr
            [0x17U][6U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out 
            = vlSelf->pe_top__DOT__systolic_array__DOT__w_out_arr
            [0x16U][7U];
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [1U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [1U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [1U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [1U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [1U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [1U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [1U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [1U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [1U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [1U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [1U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [1U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [1U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [1U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [1U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [1U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [2U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [1U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [2U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [2U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [1U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [2U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [2U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [1U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [2U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [2U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [1U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [2U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [2U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [1U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [2U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [2U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [1U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [2U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [2U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [1U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [2U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [2U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [1U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [2U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [3U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [2U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [3U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [3U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [2U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [3U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [3U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [2U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [3U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [3U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [2U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [3U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [3U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [2U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [3U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [3U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [2U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [3U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [3U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [2U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [3U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [3U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [2U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [3U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [4U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [3U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [4U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [4U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [3U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [4U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [4U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [3U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [4U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [4U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [3U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [4U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [4U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [3U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [4U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [4U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [3U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [4U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [4U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [3U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [4U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [4U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [3U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [4U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [5U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [4U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [5U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [5U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [4U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [5U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [5U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [4U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [5U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [5U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [4U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [5U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [5U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [4U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [5U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [5U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [4U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [5U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [5U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [4U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [5U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [5U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [4U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [5U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [6U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [5U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [6U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [6U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [5U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [6U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [6U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [5U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [6U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [6U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [5U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [6U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [6U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [5U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [6U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [6U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [5U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [6U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [6U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [5U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [6U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [6U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [5U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [6U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [7U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [6U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [7U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [7U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [6U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [7U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [7U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [6U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [7U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [7U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [6U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [7U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [7U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [6U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [7U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [7U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [6U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [7U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [7U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [6U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [7U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [7U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [6U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [7U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [8U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [7U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [8U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [8U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [7U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [8U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [8U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [7U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [8U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [8U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [7U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [8U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [8U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [7U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [8U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [8U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [7U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [8U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [8U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [7U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [8U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [8U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [7U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [8U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [9U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [8U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [9U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [9U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [8U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [9U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [9U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [8U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [9U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [9U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [8U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [9U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [9U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [8U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [9U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [9U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [8U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [9U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [9U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [8U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [9U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [9U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [8U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [9U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xaU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [9U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [0xaU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xaU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [9U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [0xaU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xaU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [9U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [0xaU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xaU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [9U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [0xaU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xaU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [9U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [0xaU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xaU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [9U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [0xaU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xaU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [9U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [0xaU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xaU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [9U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                           [0xaU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                            : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xbU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xaU][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xbU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xbU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xaU][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xbU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xbU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xaU][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xbU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xbU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xaU][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xbU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xbU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xaU][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xbU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xbU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xaU][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xbU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xbU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xaU][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xbU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xbU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xaU][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xbU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xcU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xbU][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xcU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xcU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xbU][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xcU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xcU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xbU][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xcU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xcU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xbU][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xcU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xcU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xbU][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xcU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xcU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xbU][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xcU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xcU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xbU][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xcU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xcU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xbU][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xcU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xdU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xcU][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xdU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xdU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xcU][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xdU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xdU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xcU][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xdU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xdU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xcU][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xdU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xdU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xcU][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xdU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xdU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xcU][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xdU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xdU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xcU][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xdU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xdU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xcU][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xdU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xeU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xdU][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xeU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xeU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xdU][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xeU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xeU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xdU][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xeU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xeU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xdU][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xeU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xeU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xdU][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xeU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xeU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xdU][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xeU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xeU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xdU][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xeU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xeU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xdU][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xeU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xfU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xeU][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xfU][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xfU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xeU][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xfU][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xfU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xeU][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xfU][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xfU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xeU][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xfU][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xfU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xeU][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xfU][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xfU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xeU][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xfU][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xfU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xeU][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xfU][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0xfU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xeU][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0xfU][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x10U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xfU][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0x10U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x10U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xfU][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0x10U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x10U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xfU][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0x10U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x10U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xfU][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0x10U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x10U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xfU][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0x10U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x10U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xfU][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0x10U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x10U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xfU][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0x10U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x10U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0xfU][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                             [0x10U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                              : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x11U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x10U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x11U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x11U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x10U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x11U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x11U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x10U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x11U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x11U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x10U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x11U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x11U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x10U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x11U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x11U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x10U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x11U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x11U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x10U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x11U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x11U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x10U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x11U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x12U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x11U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x12U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x12U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x11U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x12U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x12U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x11U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x12U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x12U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x11U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x12U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x12U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x11U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x12U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x12U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x11U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x12U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x12U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x11U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x12U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x12U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x11U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x12U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x13U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x12U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x13U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x13U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x12U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x13U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x13U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x12U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x13U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x13U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x12U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x13U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x13U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x12U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x13U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x13U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x12U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x13U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x13U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x12U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x13U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x13U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x12U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x13U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x14U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x13U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x14U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x14U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x13U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x14U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x14U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x13U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x14U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x14U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x13U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x14U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x14U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x13U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x14U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x14U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x13U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x14U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x14U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x13U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x14U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x14U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x13U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x14U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x15U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x14U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x15U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x15U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x14U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x15U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x15U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x14U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x15U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x15U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x14U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x15U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x15U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x14U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x15U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x15U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x14U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x15U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x15U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x14U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x15U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x15U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x14U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x15U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x16U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x15U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x16U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x16U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x15U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x16U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x16U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x15U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x16U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x16U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x15U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x16U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x16U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x15U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x16U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x16U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x15U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x16U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x16U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x15U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x16U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x16U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x15U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x16U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x17U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x16U][0U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x17U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x17U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x16U][1U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x17U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x17U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x16U][2U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x17U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x17U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x16U][3U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x17U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x17U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x16U][4U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x17U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x17U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x16U][5U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x17U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x17U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x16U][6U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x17U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                               : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0x17U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr
               [0x16U][7U] : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                              [0x17U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                               : 0U));
    } else {
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__x_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__w_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__1__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__2__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__3__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__4__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__5__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__6__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__7__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__8__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__9__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__10__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__11__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__12__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__13__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__14__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__15__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__16__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__17__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__18__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__19__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__20__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__21__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__22__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__y_out = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__23__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__y_out = 0U;
    }
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__10(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__10\n"); );
    // Body
    vlSelf->pe_top__DOT__rst_im2col = vlSelf->__Vdly__pe_top__DOT__rst_im2col;
    vlSelf->pe_top__DOT__data_rd = ((0x4fffU >= (0x7fffU 
                                                 & vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg))
                                     ? vlSelf->pe_top__DOT__mem
                                    [(0x7fffU & vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg)]
                                     : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__0);
    if (vlSelf->__Vdlyvset__pe_top__DOT__mem__v0) {
        vlSelf->pe_top__DOT__mem[vlSelf->__Vdlyvdim0__pe_top__DOT__mem__v0] 
            = vlSelf->__Vdlyvval__pe_top__DOT__mem__v0;
    }
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__11(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__11\n"); );
    // Body
    vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg;
}

void Vtop___024root___nba_sequent__TOP__0(Vtop___024root* vlSelf);
void Vtop___024root___nba_sequent__TOP__1(Vtop___024root* vlSelf);
void Vtop___024root___nba_sequent__TOP__2(Vtop___024root* vlSelf);
void Vtop___024root___nba_sequent__TOP__3(Vtop___024root* vlSelf);
void Vtop___024root___nba_sequent__TOP__4(Vtop___024root* vlSelf);
void Vtop___024root___nba_sequent__TOP__5(Vtop___024root* vlSelf);
void Vtop___024root___nba_sequent__TOP__6(Vtop___024root* vlSelf);

void Vtop___024root___eval_nba(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_nba\n"); );
    // Body
    if (vlSelf->__VnbaTriggered.at(0U)) {
        Vtop___024root___nba_sequent__TOP__0(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(3U)) {
        Vtop___024root___nba_sequent__TOP__1(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(1U)) {
        Vtop___024root___nba_sequent__TOP__2(vlSelf);
        Vtop___024root___nba_sequent__TOP__3(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(2U)) {
        Vtop___024root___nba_sequent__TOP__4(vlSelf);
        vlSelf->__Vm_traceActivity[1U] = 1U;
        Vtop___024root___nba_sequent__TOP__5(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(1U)) {
        Vtop___024root___nba_sequent__TOP__6(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(0U)) {
        Vtop___024root___nba_sequent__TOP__7(vlSelf);
        vlSelf->__Vm_traceActivity[2U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(2U)) {
        Vtop___024root___nba_sequent__TOP__8(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(3U)) {
        Vtop___024root___nba_sequent__TOP__9(vlSelf);
        vlSelf->__Vm_traceActivity[3U] = 1U;
    }
    if ((vlSelf->__VnbaTriggered.at(0U) | vlSelf->__VnbaTriggered.at(2U))) {
        Vtop___024root___nba_comb__TOP__0(vlSelf);
        vlSelf->__Vm_traceActivity[4U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(0U)) {
        Vtop___024root___nba_sequent__TOP__10(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(3U)) {
        Vtop___024root___nba_sequent__TOP__11(vlSelf);
    }
}

void Vtop___024root___eval_triggers__act(Vtop___024root* vlSelf);
#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__act(Vtop___024root* vlSelf);
#endif  // VL_DEBUG
void Vtop___024root___eval_act(Vtop___024root* vlSelf);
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
