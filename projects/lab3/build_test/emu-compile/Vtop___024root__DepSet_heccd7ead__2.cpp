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
    vlSelf->pe_top__DOT__systolic_done = vlSelf->__Vdly__pe_top__DOT__systolic_done;
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__8(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__8\n"); );
    // Init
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
    CData/*0:0*/ __Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim0__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*1:0*/ __Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim1__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*1:0*/ __Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvdim2__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*0:0*/ __Vdlyvdim3__pe_top__DOT__im2col__DOT__feature_map__v0;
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
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase = 2U;
                } else if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase))) {
                    vlSelf->pe_top__DOT__mem_wr_en = 1U;
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase = 3U;
                } else if (VL_UNLIKELY((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__write_phase)))) {
                    vlSelf->pe_top__DOT__mem_wr_en = 0U;
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase = 1U;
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
                    if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt))) {
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt = 0U;
                        if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt))) {
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt = 0U;
                            if (vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt) {
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0U;
                                if (vlSelf->pe_top__DOT__im2col__DOT__fn_s) {
                                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fn_s = 0U;
                                    vlSelf->pe_top__DOT__im2col_done = 1U;
                                    vlSelf->pe_top__DOT__mem_wr_en = 0U;
                                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state = 5U;
                                } else {
                                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fn_s 
                                        = (1U & ((IData)(1U) 
                                                 + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fn_s)));
                                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                        = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                }
                            } else {
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt 
                                    = (1U & ((IData)(1U) 
                                             + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt)));
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                    = ((IData)(1U) 
                                       + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                            }
                        } else {
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt 
                                = (3U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt)));
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                        }
                    } else {
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt 
                            = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt)));
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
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
                    vlSelf->__Vdlyvset__pe_top__DOT__im2col__DOT__weight_map__v0 = 1U;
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
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = 0U;
                    if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt))) {
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt = 0U;
                        if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt))) {
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt = 0U;
                            if (vlSelf->pe_top__DOT__im2col__DOT__fn_w) {
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = 0x1000U;
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fn_w = 0U;
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state = 4U;
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase = 1U;
                            } else {
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fn_w 
                                    = (1U & ((IData)(1U) 
                                             + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fn_w)));
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                                    = ((IData)(1U) 
                                       + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                            }
                        } else {
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt 
                                = (3U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt)));
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                        }
                    } else {
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt 
                            = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt)));
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg);
                    }
                } else {
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt 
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
                          & VL_GTS_III(32, 3U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h)) 
                         & VL_LTES_III(32, 0U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w)) 
                        & VL_GTS_III(32, 4U, vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w))
                        ? vlSelf->pe_top__DOT__im2col__DOT__feature_map
                       [((0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_s)) 
                         & (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_s))]
                       [((2U >= (3U & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h))
                          ? (3U & vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h)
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
                          2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt),
                          2,vlSelf->pe_top__DOT__im2col__DOT__ow_cnt,
                          2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),
                          2,vlSelf->pe_top__DOT__im2col__DOT__fw_cnt,
                          1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt),
                          32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h,
                          32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w,
                          32,vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val,
                          32,vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt))) {
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_cnt = 0U;
                    if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt))) {
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_cnt = 0U;
                        if (vlSelf->pe_top__DOT__im2col__DOT__ch_cnt) {
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0U;
                            if ((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt))) {
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ow_cnt = 0U;
                                if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt))) {
                                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0U;
                                    if (vlSelf->pe_top__DOT__im2col__DOT__n_s) {
                                        vlSelf->pe_top__DOT__im2col__DOT__n_s 
                                            = (1U & 
                                               ((IData)(1U) 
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
                                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__oh_cnt 
                                        = (3U & ((IData)(1U) 
                                                 + (IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt)));
                                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                        = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                }
                            } else {
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ow_cnt 
                                    = (3U & ((IData)(1U) 
                                             + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt)));
                                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                    = ((IData)(1U) 
                                       + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                            }
                        } else {
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_cnt 
                                = (1U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt)));
                            vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                        }
                    } else {
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_cnt 
                            = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt)));
                        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                            = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                    }
                } else {
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_cnt 
                        = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt)));
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                        = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                }
            }
        } else if (VL_UNLIKELY((1U & (IData)(vlSelf->pe_top__DOT__im2col__DOT__state)))) {
            vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_hd1392156__0 
                = vlSelf->pe_top__DOT__data_rd;
            if (VL_LIKELY(((2U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt)) 
                           & (0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_cnt))))) {
                __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0 
                    = vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_hd1392156__0;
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
                      2,(IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt),
                      2,vlSelf->pe_top__DOT__im2col__DOT__w_cnt,
                      1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt),
                      32,vlSelf->pe_top__DOT__data_rd);
            if (vlSelf->pe_top__DOT__im2col__DOT__c_cnt) {
                vlSelf->__Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0U;
                if ((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__w_cnt))) {
                    vlSelf->__Vdly__pe_top__DOT__im2col__DOT__w_cnt = 0U;
                    if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt))) {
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
                            = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt)));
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
                    = (1U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt)));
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
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ow_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fn_w = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fn_s = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = 0x2000U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state = 0U;
        vlSelf->pe_top__DOT__im2col_done = 0U;
        vlSelf->pe_top__DOT__mem_wr_en = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg = 0U;
    }
    vlSelf->pe_top__DOT__im2col__DOT__state = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__state;
    vlSelf->pe_top__DOT__im2col__DOT__write_phase = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__write_phase;
    vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fn_s = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fn_s;
    vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg;
    vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fn_w = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fn_w;
    vlSelf->pe_top__DOT__im2col__DOT__fw_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fw_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fh_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__fh_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ch_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ch_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ow_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__ow_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__oh_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__oh_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__c_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__c_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__w_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__h_cnt = vlSelf->__Vdly__pe_top__DOT__im2col__DOT__h_cnt;
    if (vlSelf->__Vdlyvset__pe_top__DOT__im2col__DOT__weight_map__v0) {
        vlSelf->pe_top__DOT__im2col__DOT__weight_map[__Vdlyvdim0__pe_top__DOT__im2col__DOT__weight_map__v0][__Vdlyvdim1__pe_top__DOT__im2col__DOT__weight_map__v0][__Vdlyvdim2__pe_top__DOT__im2col__DOT__weight_map__v0][__Vdlyvdim3__pe_top__DOT__im2col__DOT__weight_map__v0] 
            = __Vdlyvval__pe_top__DOT__im2col__DOT__weight_map__v0;
    }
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
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][0U] 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0U][0U] ? 0U : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                                [0U][0U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__0__KET____DOT__PE_inst__DOT__acc
                                 : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][1U] 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0U][1U] ? 0U : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                                [0U][1U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__1__KET____DOT__PE_inst__DOT__acc
                                 : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][2U] 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0U][2U] ? 0U : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                                [0U][2U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__2__KET____DOT__PE_inst__DOT__acc
                                 : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][3U] 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0U][3U] ? 0U : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                                [0U][3U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__3__KET____DOT__PE_inst__DOT__acc
                                 : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][4U] 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0U][4U] ? 0U : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                                [0U][4U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__4__KET____DOT__PE_inst__DOT__acc
                                 : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][5U] 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0U][5U] ? 0U : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                                [0U][5U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__5__KET____DOT__PE_inst__DOT__acc
                                 : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][6U] 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0U][6U] ? 0U : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                                [0U][6U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__6__KET____DOT__PE_inst__DOT__acc
                                 : 0U));
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][7U] 
            = (vlSelf->pe_top__DOT__systolic_array__DOT__bypass_arr
               [0U][7U] ? 0U : (vlSelf->pe_top__DOT__systolic_array__DOT__output_en_arr
                                [0U][7U] ? vlSelf->pe_top__DOT__systolic_array__DOT__pe_row__BRA__0__KET____DOT__pe_col__BRA__7__KET____DOT__PE_inst__DOT__acc
                                 : 0U));
    } else {
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][0U] = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][1U] = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][2U] = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][3U] = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][4U] = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][5U] = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][6U] = 0U;
        vlSelf->pe_top__DOT__systolic_array__DOT__y_out_arr[0U][7U] = 0U;
    }
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__9(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__9\n"); );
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

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__10(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__10\n"); );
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
void Vtop___024root___act_sequent__TOP__0(Vtop___024root* vlSelf);

void Vtop___024root___eval_nba(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_nba\n"); );
    // Body
    if (vlSelf->__VnbaTriggered.at(1U)) {
        Vtop___024root___nba_sequent__TOP__0(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(2U)) {
        Vtop___024root___nba_sequent__TOP__1(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(4U)) {
        Vtop___024root___nba_sequent__TOP__2(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(3U)) {
        Vtop___024root___nba_sequent__TOP__3(vlSelf);
        vlSelf->__Vm_traceActivity[2U] = 1U;
        Vtop___024root___nba_sequent__TOP__4(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(2U)) {
        Vtop___024root___nba_sequent__TOP__5(vlSelf);
        vlSelf->__Vm_traceActivity[3U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(1U)) {
        Vtop___024root___nba_sequent__TOP__6(vlSelf);
        vlSelf->__Vm_traceActivity[4U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(3U)) {
        Vtop___024root___nba_sequent__TOP__7(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(4U)) {
        Vtop___024root___nba_sequent__TOP__8(vlSelf);
        vlSelf->__Vm_traceActivity[5U] = 1U;
    }
    if ((vlSelf->__VnbaTriggered.at(1U) | vlSelf->__VnbaTriggered.at(3U))) {
        Vtop___024root___nba_comb__TOP__0(vlSelf);
        vlSelf->__Vm_traceActivity[6U] = 1U;
    }
    if (((vlSelf->__VnbaTriggered.at(0U) | vlSelf->__VnbaTriggered.at(1U)) 
         | vlSelf->__VnbaTriggered.at(3U))) {
        Vtop___024root___act_sequent__TOP__0(vlSelf);
        vlSelf->__Vm_traceActivity[7U] = 1U;
    }
    if (vlSelf->__VnbaTriggered.at(1U)) {
        Vtop___024root___nba_sequent__TOP__9(vlSelf);
    }
    if (vlSelf->__VnbaTriggered.at(4U)) {
        Vtop___024root___nba_sequent__TOP__10(vlSelf);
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
    VlTriggerVec<5> __VpreTriggered;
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
