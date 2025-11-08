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
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v8 = 
        vlSelf->pe_top__DOT__mem[0x1008U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v8 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v8 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v9 = 
        vlSelf->pe_top__DOT__mem[0x1009U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v9 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v9 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v10 
        = vlSelf->pe_top__DOT__mem[0x100aU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v10 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v10 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v11 
        = vlSelf->pe_top__DOT__mem[0x100bU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v11 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v11 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v12 
        = vlSelf->pe_top__DOT__mem[0x100cU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v12 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v12 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v13 
        = vlSelf->pe_top__DOT__mem[0x100dU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v13 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v13 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v14 
        = vlSelf->pe_top__DOT__mem[0x100eU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v14 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v14 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v15 
        = vlSelf->pe_top__DOT__mem[0x100fU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v15 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v15 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v16 
        = vlSelf->pe_top__DOT__mem[0x1010U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v16 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v16 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v17 
        = vlSelf->pe_top__DOT__mem[0x1011U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v17 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v17 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v18 
        = vlSelf->pe_top__DOT__mem[0x1012U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v18 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v18 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v19 
        = vlSelf->pe_top__DOT__mem[0x1013U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v19 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v19 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v20 
        = vlSelf->pe_top__DOT__mem[0x1014U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v20 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v20 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v21 
        = vlSelf->pe_top__DOT__mem[0x1015U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v21 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v21 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v22 
        = vlSelf->pe_top__DOT__mem[0x1016U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v22 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v22 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v23 
        = vlSelf->pe_top__DOT__mem[0x1017U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v23 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v23 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v24 
        = vlSelf->pe_top__DOT__mem[0x1018U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v24 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v24 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v25 
        = vlSelf->pe_top__DOT__mem[0x1019U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v25 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v25 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v26 
        = vlSelf->pe_top__DOT__mem[0x101aU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v26 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v26 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v27 
        = vlSelf->pe_top__DOT__mem[0x101bU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v27 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v27 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v28 
        = vlSelf->pe_top__DOT__mem[0x101cU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v28 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v28 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v29 
        = vlSelf->pe_top__DOT__mem[0x101dU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v29 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v29 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v30 
        = vlSelf->pe_top__DOT__mem[0x101eU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v30 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v30 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v31 
        = vlSelf->pe_top__DOT__mem[0x101fU];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v31 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v31 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v32 
        = vlSelf->pe_top__DOT__mem[0x1020U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v32 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v32 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v33 
        = vlSelf->pe_top__DOT__mem[0x1021U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v33 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v33 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v34 
        = vlSelf->pe_top__DOT__mem[0x1022U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v34 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v34 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v35 
        = vlSelf->pe_top__DOT__mem[0x1023U];
    vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v35 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v35 = 0x20U;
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
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v3 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v4 = 
        vlSelf->pe_top__DOT__mem[0x2004U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v4 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v4 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v5 = 
        vlSelf->pe_top__DOT__mem[0x2005U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v5 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v5 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v6 = 
        vlSelf->pe_top__DOT__mem[0x2006U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v6 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v6 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v7 = 
        vlSelf->pe_top__DOT__mem[0x2007U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v7 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v7 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v8 = 
        vlSelf->pe_top__DOT__mem[0x2008U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v8 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v8 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v9 = 
        vlSelf->pe_top__DOT__mem[0x2009U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v9 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v9 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v10 
        = vlSelf->pe_top__DOT__mem[0x200aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v10 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v10 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v11 
        = vlSelf->pe_top__DOT__mem[0x200bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v11 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v11 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v12 
        = vlSelf->pe_top__DOT__mem[0x200cU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v12 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v12 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v13 
        = vlSelf->pe_top__DOT__mem[0x200dU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v13 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v13 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v14 
        = vlSelf->pe_top__DOT__mem[0x200eU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v14 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v14 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v15 
        = vlSelf->pe_top__DOT__mem[0x200fU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v15 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v15 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v16 
        = vlSelf->pe_top__DOT__mem[0x2010U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v16 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v16 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v17 
        = vlSelf->pe_top__DOT__mem[0x2011U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v17 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v17 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v18 
        = vlSelf->pe_top__DOT__mem[0x2012U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v18 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v18 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v19 
        = vlSelf->pe_top__DOT__mem[0x2013U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v19 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v19 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v20 
        = vlSelf->pe_top__DOT__mem[0x2014U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v20 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v20 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v21 
        = vlSelf->pe_top__DOT__mem[0x2015U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v21 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v21 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v22 
        = vlSelf->pe_top__DOT__mem[0x2016U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v22 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v22 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v23 
        = vlSelf->pe_top__DOT__mem[0x2017U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v23 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v23 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v24 
        = vlSelf->pe_top__DOT__mem[0x2018U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v24 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v24 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v25 
        = vlSelf->pe_top__DOT__mem[0x2019U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v25 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v25 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v26 
        = vlSelf->pe_top__DOT__mem[0x201aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v26 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v26 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v27 
        = vlSelf->pe_top__DOT__mem[0x201bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v27 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v27 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v28 
        = vlSelf->pe_top__DOT__mem[0x201cU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v28 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v28 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v29 
        = vlSelf->pe_top__DOT__mem[0x201dU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v29 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v29 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v30 
        = vlSelf->pe_top__DOT__mem[0x201eU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v30 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v30 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v31 
        = vlSelf->pe_top__DOT__mem[0x201fU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v31 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v31 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v32 
        = vlSelf->pe_top__DOT__mem[0x2020U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v32 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v32 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v33 
        = vlSelf->pe_top__DOT__mem[0x2021U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v33 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v33 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v34 
        = vlSelf->pe_top__DOT__mem[0x2022U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v34 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v34 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v35 
        = vlSelf->pe_top__DOT__mem[0x2023U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v35 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v35 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v36 
        = vlSelf->pe_top__DOT__mem[0x2024U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v36 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v36 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v37 
        = vlSelf->pe_top__DOT__mem[0x2025U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v37 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v37 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v38 
        = vlSelf->pe_top__DOT__mem[0x2026U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v38 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v38 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v39 
        = vlSelf->pe_top__DOT__mem[0x2027U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v39 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v39 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v40 
        = vlSelf->pe_top__DOT__mem[0x2028U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v40 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v40 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v41 
        = vlSelf->pe_top__DOT__mem[0x2029U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v41 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v41 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v42 
        = vlSelf->pe_top__DOT__mem[0x202aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v42 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v42 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v43 
        = vlSelf->pe_top__DOT__mem[0x202bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v43 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v43 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v44 
        = vlSelf->pe_top__DOT__mem[0x202cU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v44 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v44 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v45 
        = vlSelf->pe_top__DOT__mem[0x202dU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v45 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v45 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v46 
        = vlSelf->pe_top__DOT__mem[0x202eU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v46 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v46 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v47 
        = vlSelf->pe_top__DOT__mem[0x202fU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v47 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v47 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v48 
        = vlSelf->pe_top__DOT__mem[0x2030U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v48 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v48 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v49 
        = vlSelf->pe_top__DOT__mem[0x2031U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v49 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v49 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v50 
        = vlSelf->pe_top__DOT__mem[0x2032U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v50 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v50 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v51 
        = vlSelf->pe_top__DOT__mem[0x2033U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v51 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v51 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v52 
        = vlSelf->pe_top__DOT__mem[0x2034U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v52 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v52 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v53 
        = vlSelf->pe_top__DOT__mem[0x2035U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v53 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v53 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v54 
        = vlSelf->pe_top__DOT__mem[0x2036U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v54 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v54 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v55 
        = vlSelf->pe_top__DOT__mem[0x2037U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v55 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v55 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v56 
        = vlSelf->pe_top__DOT__mem[0x2038U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v56 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v56 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v57 
        = vlSelf->pe_top__DOT__mem[0x2039U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v57 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v57 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v58 
        = vlSelf->pe_top__DOT__mem[0x203aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v58 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v58 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v59 
        = vlSelf->pe_top__DOT__mem[0x203bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v59 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v59 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v60 
        = vlSelf->pe_top__DOT__mem[0x203cU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v60 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v60 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v61 
        = vlSelf->pe_top__DOT__mem[0x203dU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v61 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v61 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v62 
        = vlSelf->pe_top__DOT__mem[0x203eU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v62 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v62 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v63 
        = vlSelf->pe_top__DOT__mem[0x203fU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v63 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v63 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v64 
        = vlSelf->pe_top__DOT__mem[0x2040U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v64 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v64 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v65 
        = vlSelf->pe_top__DOT__mem[0x2041U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v65 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v65 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v66 
        = vlSelf->pe_top__DOT__mem[0x2042U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v66 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v66 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v67 
        = vlSelf->pe_top__DOT__mem[0x2043U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v67 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v67 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v68 
        = vlSelf->pe_top__DOT__mem[0x2044U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v68 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v68 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v69 
        = vlSelf->pe_top__DOT__mem[0x2045U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v69 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v69 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v70 
        = vlSelf->pe_top__DOT__mem[0x2046U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v70 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v70 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v71 
        = vlSelf->pe_top__DOT__mem[0x2047U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v71 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v71 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v72 
        = vlSelf->pe_top__DOT__mem[0x2048U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v72 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v72 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v73 
        = vlSelf->pe_top__DOT__mem[0x2049U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v73 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v73 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v74 
        = vlSelf->pe_top__DOT__mem[0x204aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v74 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v74 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v75 
        = vlSelf->pe_top__DOT__mem[0x204bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v75 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v75 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v76 
        = vlSelf->pe_top__DOT__mem[0x204cU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v76 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v76 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v77 
        = vlSelf->pe_top__DOT__mem[0x204dU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v77 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v77 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v78 
        = vlSelf->pe_top__DOT__mem[0x204eU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v78 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v78 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v79 
        = vlSelf->pe_top__DOT__mem[0x204fU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v79 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v79 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v80 
        = vlSelf->pe_top__DOT__mem[0x2050U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v80 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v80 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v81 
        = vlSelf->pe_top__DOT__mem[0x2051U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v81 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v81 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v82 
        = vlSelf->pe_top__DOT__mem[0x2052U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v82 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v82 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v83 
        = vlSelf->pe_top__DOT__mem[0x2053U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v83 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v83 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v84 
        = vlSelf->pe_top__DOT__mem[0x2054U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v84 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v84 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v85 
        = vlSelf->pe_top__DOT__mem[0x2055U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v85 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v85 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v86 
        = vlSelf->pe_top__DOT__mem[0x2056U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v86 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v86 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v87 
        = vlSelf->pe_top__DOT__mem[0x2057U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v87 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v87 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v88 
        = vlSelf->pe_top__DOT__mem[0x2058U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v88 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v88 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v89 
        = vlSelf->pe_top__DOT__mem[0x2059U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v89 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v89 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v90 
        = vlSelf->pe_top__DOT__mem[0x205aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v90 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v90 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v91 
        = vlSelf->pe_top__DOT__mem[0x205bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v91 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v91 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v92 
        = vlSelf->pe_top__DOT__mem[0x205cU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v92 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v92 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v93 
        = vlSelf->pe_top__DOT__mem[0x205dU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v93 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v93 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v94 
        = vlSelf->pe_top__DOT__mem[0x205eU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v94 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v94 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v95 
        = vlSelf->pe_top__DOT__mem[0x205fU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v95 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v95 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v96 
        = vlSelf->pe_top__DOT__mem[0x2060U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v96 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v96 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v97 
        = vlSelf->pe_top__DOT__mem[0x2061U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v97 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v97 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v98 
        = vlSelf->pe_top__DOT__mem[0x2062U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v98 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v98 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v99 
        = vlSelf->pe_top__DOT__mem[0x2063U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v99 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v99 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v100 
        = vlSelf->pe_top__DOT__mem[0x2064U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v100 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v100 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v101 
        = vlSelf->pe_top__DOT__mem[0x2065U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v101 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v101 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v102 
        = vlSelf->pe_top__DOT__mem[0x2066U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v102 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v102 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v103 
        = vlSelf->pe_top__DOT__mem[0x2067U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v103 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v103 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v104 
        = vlSelf->pe_top__DOT__mem[0x2068U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v104 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v104 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v105 
        = vlSelf->pe_top__DOT__mem[0x2069U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v105 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v105 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v106 
        = vlSelf->pe_top__DOT__mem[0x206aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v106 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v106 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v107 
        = vlSelf->pe_top__DOT__mem[0x206bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v107 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v107 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v108 
        = vlSelf->pe_top__DOT__mem[0x206cU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v108 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v108 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v109 
        = vlSelf->pe_top__DOT__mem[0x206dU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v109 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v109 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v110 
        = vlSelf->pe_top__DOT__mem[0x206eU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v110 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v110 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v111 
        = vlSelf->pe_top__DOT__mem[0x206fU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v111 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v111 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v112 
        = vlSelf->pe_top__DOT__mem[0x2070U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v112 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v112 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v113 
        = vlSelf->pe_top__DOT__mem[0x2071U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v113 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v113 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v114 
        = vlSelf->pe_top__DOT__mem[0x2072U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v114 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v114 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v115 
        = vlSelf->pe_top__DOT__mem[0x2073U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v115 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v115 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v116 
        = vlSelf->pe_top__DOT__mem[0x2074U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v116 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v116 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v117 
        = vlSelf->pe_top__DOT__mem[0x2075U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v117 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v117 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v118 
        = vlSelf->pe_top__DOT__mem[0x2076U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v118 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v118 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v119 
        = vlSelf->pe_top__DOT__mem[0x2077U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v119 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v119 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v120 
        = vlSelf->pe_top__DOT__mem[0x2078U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v120 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v120 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v121 
        = vlSelf->pe_top__DOT__mem[0x2079U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v121 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v121 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v122 
        = vlSelf->pe_top__DOT__mem[0x207aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v122 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v122 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v123 
        = vlSelf->pe_top__DOT__mem[0x207bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v123 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v123 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v124 
        = vlSelf->pe_top__DOT__mem[0x207cU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v124 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v124 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v125 
        = vlSelf->pe_top__DOT__mem[0x207dU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v125 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v125 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v126 
        = vlSelf->pe_top__DOT__mem[0x207eU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v126 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v126 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v127 
        = vlSelf->pe_top__DOT__mem[0x207fU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v127 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v127 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v128 
        = vlSelf->pe_top__DOT__mem[0x2080U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v128 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v128 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v129 
        = vlSelf->pe_top__DOT__mem[0x2081U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v129 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v129 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v130 
        = vlSelf->pe_top__DOT__mem[0x2082U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v130 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v130 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v131 
        = vlSelf->pe_top__DOT__mem[0x2083U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v131 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v131 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v132 
        = vlSelf->pe_top__DOT__mem[0x2084U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v132 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v132 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v133 
        = vlSelf->pe_top__DOT__mem[0x2085U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v133 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v133 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v134 
        = vlSelf->pe_top__DOT__mem[0x2086U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v134 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v134 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v135 
        = vlSelf->pe_top__DOT__mem[0x2087U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v135 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v135 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v136 
        = vlSelf->pe_top__DOT__mem[0x2088U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v136 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v136 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v137 
        = vlSelf->pe_top__DOT__mem[0x2089U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v137 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v137 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v138 
        = vlSelf->pe_top__DOT__mem[0x208aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v138 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v138 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v139 
        = vlSelf->pe_top__DOT__mem[0x208bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v139 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v139 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v140 
        = vlSelf->pe_top__DOT__mem[0x208cU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v140 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v140 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v141 
        = vlSelf->pe_top__DOT__mem[0x208dU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v141 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v141 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v142 
        = vlSelf->pe_top__DOT__mem[0x208eU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v142 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v142 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v143 
        = vlSelf->pe_top__DOT__mem[0x208fU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v143 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v143 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v144 
        = vlSelf->pe_top__DOT__mem[0x2090U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v144 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v144 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v145 
        = vlSelf->pe_top__DOT__mem[0x2091U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v145 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v145 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v146 
        = vlSelf->pe_top__DOT__mem[0x2092U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v146 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v146 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v147 
        = vlSelf->pe_top__DOT__mem[0x2093U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v147 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v147 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v148 
        = vlSelf->pe_top__DOT__mem[0x2094U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v148 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v148 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v149 
        = vlSelf->pe_top__DOT__mem[0x2095U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v149 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v149 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v150 
        = vlSelf->pe_top__DOT__mem[0x2096U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v150 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v150 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v151 
        = vlSelf->pe_top__DOT__mem[0x2097U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v151 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v151 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v152 
        = vlSelf->pe_top__DOT__mem[0x2098U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v152 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v152 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v153 
        = vlSelf->pe_top__DOT__mem[0x2099U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v153 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v153 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v154 
        = vlSelf->pe_top__DOT__mem[0x209aU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v154 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v154 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v155 
        = vlSelf->pe_top__DOT__mem[0x209bU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v155 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v155 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v156 
        = vlSelf->pe_top__DOT__mem[0x209cU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v156 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v156 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v157 
        = vlSelf->pe_top__DOT__mem[0x209dU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v157 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v157 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v158 
        = vlSelf->pe_top__DOT__mem[0x209eU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v158 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v158 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v159 
        = vlSelf->pe_top__DOT__mem[0x209fU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v159 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v159 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v160 
        = vlSelf->pe_top__DOT__mem[0x20a0U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v160 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v160 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v161 
        = vlSelf->pe_top__DOT__mem[0x20a1U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v161 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v161 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v162 
        = vlSelf->pe_top__DOT__mem[0x20a2U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v162 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v162 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v163 
        = vlSelf->pe_top__DOT__mem[0x20a3U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v163 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v163 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v164 
        = vlSelf->pe_top__DOT__mem[0x20a4U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v164 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v164 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v165 
        = vlSelf->pe_top__DOT__mem[0x20a5U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v165 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v165 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v166 
        = vlSelf->pe_top__DOT__mem[0x20a6U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v166 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v166 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v167 
        = vlSelf->pe_top__DOT__mem[0x20a7U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v167 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v167 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v168 
        = vlSelf->pe_top__DOT__mem[0x20a8U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v168 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v168 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v169 
        = vlSelf->pe_top__DOT__mem[0x20a9U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v169 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v169 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v170 
        = vlSelf->pe_top__DOT__mem[0x20aaU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v170 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v170 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v171 
        = vlSelf->pe_top__DOT__mem[0x20abU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v171 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v171 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v172 
        = vlSelf->pe_top__DOT__mem[0x20acU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v172 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v172 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v173 
        = vlSelf->pe_top__DOT__mem[0x20adU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v173 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v173 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v174 
        = vlSelf->pe_top__DOT__mem[0x20aeU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v174 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v174 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v175 
        = vlSelf->pe_top__DOT__mem[0x20afU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v175 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v175 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v176 
        = vlSelf->pe_top__DOT__mem[0x20b0U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v176 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v176 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v177 
        = vlSelf->pe_top__DOT__mem[0x20b1U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v177 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v177 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v178 
        = vlSelf->pe_top__DOT__mem[0x20b2U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v178 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v178 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v179 
        = vlSelf->pe_top__DOT__mem[0x20b3U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v179 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v179 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v180 
        = vlSelf->pe_top__DOT__mem[0x20b4U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v180 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v180 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v181 
        = vlSelf->pe_top__DOT__mem[0x20b5U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v181 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v181 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v182 
        = vlSelf->pe_top__DOT__mem[0x20b6U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v182 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v182 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v183 
        = vlSelf->pe_top__DOT__mem[0x20b7U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v183 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v183 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v184 
        = vlSelf->pe_top__DOT__mem[0x20b8U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v184 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v184 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v185 
        = vlSelf->pe_top__DOT__mem[0x20b9U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v185 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v185 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v186 
        = vlSelf->pe_top__DOT__mem[0x20baU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v186 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v186 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v187 
        = vlSelf->pe_top__DOT__mem[0x20bbU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v187 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v187 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v188 
        = vlSelf->pe_top__DOT__mem[0x20bcU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v188 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v188 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v189 
        = vlSelf->pe_top__DOT__mem[0x20bdU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v189 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v189 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v190 
        = vlSelf->pe_top__DOT__mem[0x20beU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v190 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v190 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v191 
        = vlSelf->pe_top__DOT__mem[0x20bfU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v191 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v191 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v192 
        = vlSelf->pe_top__DOT__mem[0x20c0U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v192 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v192 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v193 
        = vlSelf->pe_top__DOT__mem[0x20c1U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v193 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v193 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v194 
        = vlSelf->pe_top__DOT__mem[0x20c2U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v194 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v194 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v195 
        = vlSelf->pe_top__DOT__mem[0x20c3U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v195 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v195 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v196 
        = vlSelf->pe_top__DOT__mem[0x20c4U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v196 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v196 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v197 
        = vlSelf->pe_top__DOT__mem[0x20c5U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v197 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v197 = 0x220U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v198 
        = vlSelf->pe_top__DOT__mem[0x20c6U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v198 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v198 = 0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v199 
        = vlSelf->pe_top__DOT__mem[0x20c7U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v199 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v199 = 0x20U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v200 
        = vlSelf->pe_top__DOT__mem[0x20c8U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v200 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v200 = 0x40U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v201 
        = vlSelf->pe_top__DOT__mem[0x20c9U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v201 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v201 = 0x60U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v202 
        = vlSelf->pe_top__DOT__mem[0x20caU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v202 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v202 = 0x80U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v203 
        = vlSelf->pe_top__DOT__mem[0x20cbU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v203 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v203 = 0xa0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v204 
        = vlSelf->pe_top__DOT__mem[0x20ccU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v204 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v204 = 0xc0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v205 
        = vlSelf->pe_top__DOT__mem[0x20cdU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v205 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v205 = 0xe0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v206 
        = vlSelf->pe_top__DOT__mem[0x20ceU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v206 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v206 = 0x100U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v207 
        = vlSelf->pe_top__DOT__mem[0x20cfU];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v207 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v207 = 0x120U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v208 
        = vlSelf->pe_top__DOT__mem[0x20d0U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v208 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v208 = 0x140U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v209 
        = vlSelf->pe_top__DOT__mem[0x20d1U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v209 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v209 = 0x160U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v210 
        = vlSelf->pe_top__DOT__mem[0x20d2U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v210 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v210 = 0x180U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v211 
        = vlSelf->pe_top__DOT__mem[0x20d3U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v211 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v211 = 0x1a0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v212 
        = vlSelf->pe_top__DOT__mem[0x20d4U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v212 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v212 = 0x1c0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v213 
        = vlSelf->pe_top__DOT__mem[0x20d5U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v213 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v213 = 0x1e0U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v214 
        = vlSelf->pe_top__DOT__mem[0x20d6U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v214 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v214 = 0x200U;
    vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v215 
        = vlSelf->pe_top__DOT__mem[0x20d7U];
    vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v215 = 1U;
    vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v215 = 0x220U;
}

VL_INLINE_OPT void Vtop___024root___nba_sequent__TOP__2(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___nba_sequent__TOP__2\n"); );
    // Init
    IData/*31:0*/ __Vdly__pe_top__DOT__X_count;
    __Vdly__pe_top__DOT__X_count = 0;
    VlWide<24>/*767:0*/ __Vdly__pe_top__DOT__X;
    VL_ZERO_W(768, __Vdly__pe_top__DOT__X);
    VlWide<8>/*255:0*/ __Vdly__pe_top__DOT__W;
    VL_ZERO_W(256, __Vdly__pe_top__DOT__W);
    VlWide<24>/*767:0*/ __Vtemp_hd621b3bb__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621b47a__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621b73e__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621b676__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621b6c0__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621b77d__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621aa43__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621ad05__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621a9c1__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621aa84__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621ad48__0;
    VlWide<24>/*767:0*/ __Vtemp_hd621b3fc__0;
    VlWide<8>/*255:0*/ __Vtemp_h3b5b949f__0;
    VlWide<8>/*255:0*/ __Vtemp_h3b5b94e0__0;
    // Body
    __Vdly__pe_top__DOT__W[0U] = vlSelf->pe_top__DOT__W[0U];
    __Vdly__pe_top__DOT__W[1U] = vlSelf->pe_top__DOT__W[1U];
    __Vdly__pe_top__DOT__W[2U] = vlSelf->pe_top__DOT__W[2U];
    __Vdly__pe_top__DOT__W[3U] = vlSelf->pe_top__DOT__W[3U];
    __Vdly__pe_top__DOT__W[4U] = vlSelf->pe_top__DOT__W[4U];
    __Vdly__pe_top__DOT__W[5U] = vlSelf->pe_top__DOT__W[5U];
    __Vdly__pe_top__DOT__W[6U] = vlSelf->pe_top__DOT__W[6U];
    __Vdly__pe_top__DOT__W[7U] = vlSelf->pe_top__DOT__W[7U];
    __Vdly__pe_top__DOT__X[0U] = vlSelf->pe_top__DOT__X[0U];
    __Vdly__pe_top__DOT__X[1U] = vlSelf->pe_top__DOT__X[1U];
    __Vdly__pe_top__DOT__X[2U] = vlSelf->pe_top__DOT__X[2U];
    __Vdly__pe_top__DOT__X[3U] = vlSelf->pe_top__DOT__X[3U];
    __Vdly__pe_top__DOT__X[4U] = vlSelf->pe_top__DOT__X[4U];
    __Vdly__pe_top__DOT__X[5U] = vlSelf->pe_top__DOT__X[5U];
    __Vdly__pe_top__DOT__X[6U] = vlSelf->pe_top__DOT__X[6U];
    __Vdly__pe_top__DOT__X[7U] = vlSelf->pe_top__DOT__X[7U];
    __Vdly__pe_top__DOT__X[8U] = vlSelf->pe_top__DOT__X[8U];
    __Vdly__pe_top__DOT__X[9U] = vlSelf->pe_top__DOT__X[9U];
    __Vdly__pe_top__DOT__X[0xaU] = vlSelf->pe_top__DOT__X[0xaU];
    __Vdly__pe_top__DOT__X[0xbU] = vlSelf->pe_top__DOT__X[0xbU];
    __Vdly__pe_top__DOT__X[0xcU] = vlSelf->pe_top__DOT__X[0xcU];
    __Vdly__pe_top__DOT__X[0xdU] = vlSelf->pe_top__DOT__X[0xdU];
    __Vdly__pe_top__DOT__X[0xeU] = vlSelf->pe_top__DOT__X[0xeU];
    __Vdly__pe_top__DOT__X[0xfU] = vlSelf->pe_top__DOT__X[0xfU];
    __Vdly__pe_top__DOT__X[0x10U] = vlSelf->pe_top__DOT__X[0x10U];
    __Vdly__pe_top__DOT__X[0x11U] = vlSelf->pe_top__DOT__X[0x11U];
    __Vdly__pe_top__DOT__X[0x12U] = vlSelf->pe_top__DOT__X[0x12U];
    __Vdly__pe_top__DOT__X[0x13U] = vlSelf->pe_top__DOT__X[0x13U];
    __Vdly__pe_top__DOT__X[0x14U] = vlSelf->pe_top__DOT__X[0x14U];
    __Vdly__pe_top__DOT__X[0x15U] = vlSelf->pe_top__DOT__X[0x15U];
    __Vdly__pe_top__DOT__X[0x16U] = vlSelf->pe_top__DOT__X[0x16U];
    __Vdly__pe_top__DOT__X[0x17U] = vlSelf->pe_top__DOT__X[0x17U];
    __Vdly__pe_top__DOT__X_count = vlSelf->pe_top__DOT__X_count;
    if (vlSelf->pe_top__DOT__rst_systolic) {
        __Vdly__pe_top__DOT__X_count = ((IData)(1U) 
                                        + vlSelf->pe_top__DOT__X_count);
        if ((0x12U > vlSelf->pe_top__DOT__X_count)) {
            __Vtemp_hd621b3bb__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0U];
            __Vtemp_hd621b3bb__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [0U][1U];
            __Vtemp_hd621b3bb__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [0U][2U];
            __Vtemp_hd621b3bb__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [0U][3U];
            __Vtemp_hd621b3bb__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [0U][4U];
            __Vtemp_hd621b3bb__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [0U][5U];
            __Vtemp_hd621b3bb__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [0U][6U];
            __Vtemp_hd621b3bb__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [0U][7U];
            __Vtemp_hd621b3bb__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [0U][8U];
            __Vtemp_hd621b3bb__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [0U][9U];
            __Vtemp_hd621b3bb__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xaU];
            __Vtemp_hd621b3bb__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xbU];
            __Vtemp_hd621b3bb__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xcU];
            __Vtemp_hd621b3bb__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xdU];
            __Vtemp_hd621b3bb__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xeU];
            __Vtemp_hd621b3bb__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [0U][0xfU];
            __Vtemp_hd621b3bb__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x10U];
            __Vtemp_hd621b3bb__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x11U];
            __Vtemp_hd621b3bb__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x12U];
            __Vtemp_hd621b3bb__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x13U];
            __Vtemp_hd621b3bb__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x14U];
            __Vtemp_hd621b3bb__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x15U];
            __Vtemp_hd621b3bb__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x16U];
            __Vtemp_hd621b3bb__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [0U][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & (vlSelf->pe_top__DOT__X_count 
                                         << 5U))) ? 
                   (((0U == (0x1fU & (vlSelf->pe_top__DOT__X_count 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621b3bb__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & (vlSelf->pe_top__DOT__X_count 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & (vlSelf->pe_top__DOT__X_count 
                                                  << 5U))))) 
                    | (__Vtemp_hd621b3bb__0[(0x1fU 
                                             & vlSelf->pe_top__DOT__X_count)] 
                       >> (0x1fU & (vlSelf->pe_top__DOT__X_count 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[0U] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[0U] = 0U;
        }
        if (((1U <= vlSelf->pe_top__DOT__X_count) & 
             (0x13U > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621b47a__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0U];
            __Vtemp_hd621b47a__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [1U][1U];
            __Vtemp_hd621b47a__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [1U][2U];
            __Vtemp_hd621b47a__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [1U][3U];
            __Vtemp_hd621b47a__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [1U][4U];
            __Vtemp_hd621b47a__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [1U][5U];
            __Vtemp_hd621b47a__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [1U][6U];
            __Vtemp_hd621b47a__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [1U][7U];
            __Vtemp_hd621b47a__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [1U][8U];
            __Vtemp_hd621b47a__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [1U][9U];
            __Vtemp_hd621b47a__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xaU];
            __Vtemp_hd621b47a__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xbU];
            __Vtemp_hd621b47a__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xcU];
            __Vtemp_hd621b47a__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xdU];
            __Vtemp_hd621b47a__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xeU];
            __Vtemp_hd621b47a__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [1U][0xfU];
            __Vtemp_hd621b47a__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x10U];
            __Vtemp_hd621b47a__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x11U];
            __Vtemp_hd621b47a__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x12U];
            __Vtemp_hd621b47a__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x13U];
            __Vtemp_hd621b47a__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x14U];
            __Vtemp_hd621b47a__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x15U];
            __Vtemp_hd621b47a__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x16U];
            __Vtemp_hd621b47a__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [1U][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(1U)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(1U)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621b47a__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(1U)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(1U)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621b47a__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(1U)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(1U)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[1U] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[1U] = 0U;
        }
        if (((2U <= vlSelf->pe_top__DOT__X_count) & 
             (0x14U > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621b73e__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0U];
            __Vtemp_hd621b73e__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [2U][1U];
            __Vtemp_hd621b73e__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [2U][2U];
            __Vtemp_hd621b73e__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [2U][3U];
            __Vtemp_hd621b73e__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [2U][4U];
            __Vtemp_hd621b73e__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [2U][5U];
            __Vtemp_hd621b73e__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [2U][6U];
            __Vtemp_hd621b73e__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [2U][7U];
            __Vtemp_hd621b73e__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [2U][8U];
            __Vtemp_hd621b73e__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [2U][9U];
            __Vtemp_hd621b73e__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xaU];
            __Vtemp_hd621b73e__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xbU];
            __Vtemp_hd621b73e__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xcU];
            __Vtemp_hd621b73e__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xdU];
            __Vtemp_hd621b73e__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xeU];
            __Vtemp_hd621b73e__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [2U][0xfU];
            __Vtemp_hd621b73e__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x10U];
            __Vtemp_hd621b73e__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x11U];
            __Vtemp_hd621b73e__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x12U];
            __Vtemp_hd621b73e__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x13U];
            __Vtemp_hd621b73e__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x14U];
            __Vtemp_hd621b73e__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x15U];
            __Vtemp_hd621b73e__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x16U];
            __Vtemp_hd621b73e__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [2U][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(2U)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(2U)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621b73e__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(2U)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(2U)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621b73e__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(2U)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(2U)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[2U] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[2U] = 0U;
        }
        if (((3U <= vlSelf->pe_top__DOT__X_count) & 
             (0x15U > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621b676__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [3U][0U];
            __Vtemp_hd621b676__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [3U][1U];
            __Vtemp_hd621b676__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [3U][2U];
            __Vtemp_hd621b676__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [3U][3U];
            __Vtemp_hd621b676__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [3U][4U];
            __Vtemp_hd621b676__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [3U][5U];
            __Vtemp_hd621b676__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [3U][6U];
            __Vtemp_hd621b676__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [3U][7U];
            __Vtemp_hd621b676__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [3U][8U];
            __Vtemp_hd621b676__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [3U][9U];
            __Vtemp_hd621b676__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [3U][0xaU];
            __Vtemp_hd621b676__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [3U][0xbU];
            __Vtemp_hd621b676__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [3U][0xcU];
            __Vtemp_hd621b676__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [3U][0xdU];
            __Vtemp_hd621b676__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [3U][0xeU];
            __Vtemp_hd621b676__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [3U][0xfU];
            __Vtemp_hd621b676__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [3U][0x10U];
            __Vtemp_hd621b676__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [3U][0x11U];
            __Vtemp_hd621b676__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [3U][0x12U];
            __Vtemp_hd621b676__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [3U][0x13U];
            __Vtemp_hd621b676__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [3U][0x14U];
            __Vtemp_hd621b676__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [3U][0x15U];
            __Vtemp_hd621b676__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [3U][0x16U];
            __Vtemp_hd621b676__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [3U][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(3U)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(3U)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621b676__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(3U)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(3U)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621b676__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(3U)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(3U)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[3U] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[3U] = 0U;
        }
        if (((4U <= vlSelf->pe_top__DOT__X_count) & 
             (0x16U > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621b6c0__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [4U][0U];
            __Vtemp_hd621b6c0__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [4U][1U];
            __Vtemp_hd621b6c0__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [4U][2U];
            __Vtemp_hd621b6c0__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [4U][3U];
            __Vtemp_hd621b6c0__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [4U][4U];
            __Vtemp_hd621b6c0__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [4U][5U];
            __Vtemp_hd621b6c0__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [4U][6U];
            __Vtemp_hd621b6c0__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [4U][7U];
            __Vtemp_hd621b6c0__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [4U][8U];
            __Vtemp_hd621b6c0__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [4U][9U];
            __Vtemp_hd621b6c0__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [4U][0xaU];
            __Vtemp_hd621b6c0__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [4U][0xbU];
            __Vtemp_hd621b6c0__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [4U][0xcU];
            __Vtemp_hd621b6c0__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [4U][0xdU];
            __Vtemp_hd621b6c0__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [4U][0xeU];
            __Vtemp_hd621b6c0__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [4U][0xfU];
            __Vtemp_hd621b6c0__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [4U][0x10U];
            __Vtemp_hd621b6c0__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [4U][0x11U];
            __Vtemp_hd621b6c0__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [4U][0x12U];
            __Vtemp_hd621b6c0__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [4U][0x13U];
            __Vtemp_hd621b6c0__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [4U][0x14U];
            __Vtemp_hd621b6c0__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [4U][0x15U];
            __Vtemp_hd621b6c0__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [4U][0x16U];
            __Vtemp_hd621b6c0__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [4U][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(4U)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(4U)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621b6c0__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(4U)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(4U)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621b6c0__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(4U)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(4U)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[4U] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[4U] = 0U;
        }
        if (((5U <= vlSelf->pe_top__DOT__X_count) & 
             (0x17U > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621b77d__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [5U][0U];
            __Vtemp_hd621b77d__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [5U][1U];
            __Vtemp_hd621b77d__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [5U][2U];
            __Vtemp_hd621b77d__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [5U][3U];
            __Vtemp_hd621b77d__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [5U][4U];
            __Vtemp_hd621b77d__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [5U][5U];
            __Vtemp_hd621b77d__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [5U][6U];
            __Vtemp_hd621b77d__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [5U][7U];
            __Vtemp_hd621b77d__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [5U][8U];
            __Vtemp_hd621b77d__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [5U][9U];
            __Vtemp_hd621b77d__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [5U][0xaU];
            __Vtemp_hd621b77d__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [5U][0xbU];
            __Vtemp_hd621b77d__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [5U][0xcU];
            __Vtemp_hd621b77d__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [5U][0xdU];
            __Vtemp_hd621b77d__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [5U][0xeU];
            __Vtemp_hd621b77d__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [5U][0xfU];
            __Vtemp_hd621b77d__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [5U][0x10U];
            __Vtemp_hd621b77d__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [5U][0x11U];
            __Vtemp_hd621b77d__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [5U][0x12U];
            __Vtemp_hd621b77d__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [5U][0x13U];
            __Vtemp_hd621b77d__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [5U][0x14U];
            __Vtemp_hd621b77d__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [5U][0x15U];
            __Vtemp_hd621b77d__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [5U][0x16U];
            __Vtemp_hd621b77d__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [5U][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(5U)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(5U)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621b77d__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(5U)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(5U)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621b77d__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(5U)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(5U)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[5U] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[5U] = 0U;
        }
        if (((6U <= vlSelf->pe_top__DOT__X_count) & 
             (0x18U > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621aa43__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [6U][0U];
            __Vtemp_hd621aa43__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [6U][1U];
            __Vtemp_hd621aa43__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [6U][2U];
            __Vtemp_hd621aa43__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [6U][3U];
            __Vtemp_hd621aa43__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [6U][4U];
            __Vtemp_hd621aa43__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [6U][5U];
            __Vtemp_hd621aa43__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [6U][6U];
            __Vtemp_hd621aa43__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [6U][7U];
            __Vtemp_hd621aa43__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [6U][8U];
            __Vtemp_hd621aa43__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [6U][9U];
            __Vtemp_hd621aa43__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [6U][0xaU];
            __Vtemp_hd621aa43__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [6U][0xbU];
            __Vtemp_hd621aa43__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [6U][0xcU];
            __Vtemp_hd621aa43__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [6U][0xdU];
            __Vtemp_hd621aa43__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [6U][0xeU];
            __Vtemp_hd621aa43__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [6U][0xfU];
            __Vtemp_hd621aa43__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [6U][0x10U];
            __Vtemp_hd621aa43__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [6U][0x11U];
            __Vtemp_hd621aa43__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [6U][0x12U];
            __Vtemp_hd621aa43__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [6U][0x13U];
            __Vtemp_hd621aa43__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [6U][0x14U];
            __Vtemp_hd621aa43__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [6U][0x15U];
            __Vtemp_hd621aa43__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [6U][0x16U];
            __Vtemp_hd621aa43__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [6U][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(6U)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(6U)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621aa43__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(6U)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(6U)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621aa43__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(6U)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(6U)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[6U] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[6U] = 0U;
        }
        if (((7U <= vlSelf->pe_top__DOT__X_count) & 
             (0x19U > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621ad05__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [7U][0U];
            __Vtemp_hd621ad05__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [7U][1U];
            __Vtemp_hd621ad05__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [7U][2U];
            __Vtemp_hd621ad05__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [7U][3U];
            __Vtemp_hd621ad05__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [7U][4U];
            __Vtemp_hd621ad05__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [7U][5U];
            __Vtemp_hd621ad05__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [7U][6U];
            __Vtemp_hd621ad05__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [7U][7U];
            __Vtemp_hd621ad05__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [7U][8U];
            __Vtemp_hd621ad05__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [7U][9U];
            __Vtemp_hd621ad05__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [7U][0xaU];
            __Vtemp_hd621ad05__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [7U][0xbU];
            __Vtemp_hd621ad05__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [7U][0xcU];
            __Vtemp_hd621ad05__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [7U][0xdU];
            __Vtemp_hd621ad05__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [7U][0xeU];
            __Vtemp_hd621ad05__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [7U][0xfU];
            __Vtemp_hd621ad05__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [7U][0x10U];
            __Vtemp_hd621ad05__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [7U][0x11U];
            __Vtemp_hd621ad05__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [7U][0x12U];
            __Vtemp_hd621ad05__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [7U][0x13U];
            __Vtemp_hd621ad05__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [7U][0x14U];
            __Vtemp_hd621ad05__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [7U][0x15U];
            __Vtemp_hd621ad05__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [7U][0x16U];
            __Vtemp_hd621ad05__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [7U][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(7U)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(7U)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621ad05__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(7U)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(7U)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621ad05__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(7U)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(7U)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[7U] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[7U] = 0U;
        }
        if (((8U <= vlSelf->pe_top__DOT__X_count) & 
             (0x1aU > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621a9c1__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [8U][0U];
            __Vtemp_hd621a9c1__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [8U][1U];
            __Vtemp_hd621a9c1__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [8U][2U];
            __Vtemp_hd621a9c1__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [8U][3U];
            __Vtemp_hd621a9c1__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [8U][4U];
            __Vtemp_hd621a9c1__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [8U][5U];
            __Vtemp_hd621a9c1__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [8U][6U];
            __Vtemp_hd621a9c1__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [8U][7U];
            __Vtemp_hd621a9c1__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [8U][8U];
            __Vtemp_hd621a9c1__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [8U][9U];
            __Vtemp_hd621a9c1__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [8U][0xaU];
            __Vtemp_hd621a9c1__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [8U][0xbU];
            __Vtemp_hd621a9c1__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [8U][0xcU];
            __Vtemp_hd621a9c1__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [8U][0xdU];
            __Vtemp_hd621a9c1__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [8U][0xeU];
            __Vtemp_hd621a9c1__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [8U][0xfU];
            __Vtemp_hd621a9c1__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [8U][0x10U];
            __Vtemp_hd621a9c1__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [8U][0x11U];
            __Vtemp_hd621a9c1__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [8U][0x12U];
            __Vtemp_hd621a9c1__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [8U][0x13U];
            __Vtemp_hd621a9c1__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [8U][0x14U];
            __Vtemp_hd621a9c1__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [8U][0x15U];
            __Vtemp_hd621a9c1__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [8U][0x16U];
            __Vtemp_hd621a9c1__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [8U][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(8U)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(8U)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621a9c1__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(8U)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(8U)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621a9c1__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(8U)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(8U)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[8U] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[8U] = 0U;
        }
        if (((9U <= vlSelf->pe_top__DOT__X_count) & 
             (0x1bU > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621aa84__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [9U][0U];
            __Vtemp_hd621aa84__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [9U][1U];
            __Vtemp_hd621aa84__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [9U][2U];
            __Vtemp_hd621aa84__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [9U][3U];
            __Vtemp_hd621aa84__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [9U][4U];
            __Vtemp_hd621aa84__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [9U][5U];
            __Vtemp_hd621aa84__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [9U][6U];
            __Vtemp_hd621aa84__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [9U][7U];
            __Vtemp_hd621aa84__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [9U][8U];
            __Vtemp_hd621aa84__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [9U][9U];
            __Vtemp_hd621aa84__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [9U][0xaU];
            __Vtemp_hd621aa84__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [9U][0xbU];
            __Vtemp_hd621aa84__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [9U][0xcU];
            __Vtemp_hd621aa84__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [9U][0xdU];
            __Vtemp_hd621aa84__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [9U][0xeU];
            __Vtemp_hd621aa84__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [9U][0xfU];
            __Vtemp_hd621aa84__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [9U][0x10U];
            __Vtemp_hd621aa84__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [9U][0x11U];
            __Vtemp_hd621aa84__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [9U][0x12U];
            __Vtemp_hd621aa84__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [9U][0x13U];
            __Vtemp_hd621aa84__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [9U][0x14U];
            __Vtemp_hd621aa84__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [9U][0x15U];
            __Vtemp_hd621aa84__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [9U][0x16U];
            __Vtemp_hd621aa84__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [9U][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(9U)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(9U)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621aa84__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(9U)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(9U)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621aa84__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(9U)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(9U)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[9U] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[9U] = 0U;
        }
        if (((0xaU <= vlSelf->pe_top__DOT__X_count) 
             & (0x1cU > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621ad48__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0U];
            __Vtemp_hd621ad48__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][1U];
            __Vtemp_hd621ad48__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][2U];
            __Vtemp_hd621ad48__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][3U];
            __Vtemp_hd621ad48__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][4U];
            __Vtemp_hd621ad48__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][5U];
            __Vtemp_hd621ad48__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][6U];
            __Vtemp_hd621ad48__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][7U];
            __Vtemp_hd621ad48__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][8U];
            __Vtemp_hd621ad48__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][9U];
            __Vtemp_hd621ad48__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0xaU];
            __Vtemp_hd621ad48__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0xbU];
            __Vtemp_hd621ad48__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0xcU];
            __Vtemp_hd621ad48__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0xdU];
            __Vtemp_hd621ad48__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0xeU];
            __Vtemp_hd621ad48__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0xfU];
            __Vtemp_hd621ad48__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0x10U];
            __Vtemp_hd621ad48__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0x11U];
            __Vtemp_hd621ad48__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0x12U];
            __Vtemp_hd621ad48__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0x13U];
            __Vtemp_hd621ad48__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0x14U];
            __Vtemp_hd621ad48__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0x15U];
            __Vtemp_hd621ad48__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0x16U];
            __Vtemp_hd621ad48__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [0xaU][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(0xaU)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(0xaU)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621ad48__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(0xaU)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(0xaU)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621ad48__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(0xaU)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(0xaU)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[0xaU] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[0xaU] = 0U;
        }
        if (((0xbU <= vlSelf->pe_top__DOT__X_count) 
             & (0x1dU > vlSelf->pe_top__DOT__X_count))) {
            __Vtemp_hd621b3fc__0[0U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0U];
            __Vtemp_hd621b3fc__0[1U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][1U];
            __Vtemp_hd621b3fc__0[2U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][2U];
            __Vtemp_hd621b3fc__0[3U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][3U];
            __Vtemp_hd621b3fc__0[4U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][4U];
            __Vtemp_hd621b3fc__0[5U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][5U];
            __Vtemp_hd621b3fc__0[6U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][6U];
            __Vtemp_hd621b3fc__0[7U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][7U];
            __Vtemp_hd621b3fc__0[8U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][8U];
            __Vtemp_hd621b3fc__0[9U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][9U];
            __Vtemp_hd621b3fc__0[0xaU] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0xaU];
            __Vtemp_hd621b3fc__0[0xbU] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0xbU];
            __Vtemp_hd621b3fc__0[0xcU] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0xcU];
            __Vtemp_hd621b3fc__0[0xdU] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0xdU];
            __Vtemp_hd621b3fc__0[0xeU] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0xeU];
            __Vtemp_hd621b3fc__0[0xfU] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0xfU];
            __Vtemp_hd621b3fc__0[0x10U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0x10U];
            __Vtemp_hd621b3fc__0[0x11U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0x11U];
            __Vtemp_hd621b3fc__0[0x12U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0x12U];
            __Vtemp_hd621b3fc__0[0x13U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0x13U];
            __Vtemp_hd621b3fc__0[0x14U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0x14U];
            __Vtemp_hd621b3fc__0[0x15U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0x15U];
            __Vtemp_hd621b3fc__0[0x16U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0x16U];
            __Vtemp_hd621b3fc__0[0x17U] = vlSelf->pe_top__DOT__X_buffer
                [0xbU][0x17U];
            vlSelf->pe_top__DOT____Vlvbound_hb435e473__0 
                = ((0x2ffU >= (0x3ffU & ((vlSelf->pe_top__DOT__X_count 
                                          - (IData)(0xbU)) 
                                         << 5U))) ? 
                   (((0U == (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                       - (IData)(0xbU)) 
                                      << 5U))) ? 0U
                      : (__Vtemp_hd621b3fc__0[(((IData)(0x1fU) 
                                                + (0x3ffU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(0xbU)) 
                                                      << 5U))) 
                                               >> 5U)] 
                         << ((IData)(0x20U) - (0x1fU 
                                               & ((vlSelf->pe_top__DOT__X_count 
                                                   - (IData)(0xbU)) 
                                                  << 5U))))) 
                    | (__Vtemp_hd621b3fc__0[(0x1fU 
                                             & (vlSelf->pe_top__DOT__X_count 
                                                - (IData)(0xbU)))] 
                       >> (0x1fU & ((vlSelf->pe_top__DOT__X_count 
                                     - (IData)(0xbU)) 
                                    << 5U)))) : vlSelf->pe_top__DOT____Vxrand_h9b47bc05__3);
            __Vdly__pe_top__DOT__X[0xbU] = vlSelf->pe_top__DOT____Vlvbound_hb435e473__0;
        } else {
            __Vdly__pe_top__DOT__X[0xbU] = 0U;
        }
        vlSelf->pe_top__DOT__a = 0xcU;
        __Vtemp_h3b5b949f__0[0U] = vlSelf->pe_top__DOT__W_buffer
            [0U][0U];
        __Vtemp_h3b5b949f__0[1U] = vlSelf->pe_top__DOT__W_buffer
            [0U][1U];
        __Vtemp_h3b5b949f__0[2U] = vlSelf->pe_top__DOT__W_buffer
            [0U][2U];
        __Vtemp_h3b5b949f__0[3U] = vlSelf->pe_top__DOT__W_buffer
            [0U][3U];
        __Vtemp_h3b5b949f__0[4U] = vlSelf->pe_top__DOT__W_buffer
            [0U][4U];
        __Vtemp_h3b5b949f__0[5U] = vlSelf->pe_top__DOT__W_buffer
            [0U][5U];
        __Vtemp_h3b5b949f__0[6U] = vlSelf->pe_top__DOT__W_buffer
            [0U][6U];
        __Vtemp_h3b5b949f__0[7U] = vlSelf->pe_top__DOT__W_buffer
            [0U][7U];
        __Vdly__pe_top__DOT__W[0U] = ((0x12U > vlSelf->pe_top__DOT__X_count)
                                       ? (((0U == (0x1fU 
                                                   & (vlSelf->pe_top__DOT__X_count 
                                                      << 5U)))
                                            ? 0U : 
                                           (__Vtemp_h3b5b949f__0[
                                            (((IData)(0x1fU) 
                                              + (0xffU 
                                                 & (vlSelf->pe_top__DOT__X_count 
                                                    << 5U))) 
                                             >> 5U)] 
                                            << ((IData)(0x20U) 
                                                - (0x1fU 
                                                   & (vlSelf->pe_top__DOT__X_count 
                                                      << 5U))))) 
                                          | (__Vtemp_h3b5b949f__0[
                                             (7U & vlSelf->pe_top__DOT__X_count)] 
                                             >> (0x1fU 
                                                 & (vlSelf->pe_top__DOT__X_count 
                                                    << 5U))))
                                       : 0U);
        __Vtemp_h3b5b94e0__0[0U] = vlSelf->pe_top__DOT__W_buffer
            [1U][0U];
        __Vtemp_h3b5b94e0__0[1U] = vlSelf->pe_top__DOT__W_buffer
            [1U][1U];
        __Vtemp_h3b5b94e0__0[2U] = vlSelf->pe_top__DOT__W_buffer
            [1U][2U];
        __Vtemp_h3b5b94e0__0[3U] = vlSelf->pe_top__DOT__W_buffer
            [1U][3U];
        __Vtemp_h3b5b94e0__0[4U] = vlSelf->pe_top__DOT__W_buffer
            [1U][4U];
        __Vtemp_h3b5b94e0__0[5U] = vlSelf->pe_top__DOT__W_buffer
            [1U][5U];
        __Vtemp_h3b5b94e0__0[6U] = vlSelf->pe_top__DOT__W_buffer
            [1U][6U];
        __Vtemp_h3b5b94e0__0[7U] = vlSelf->pe_top__DOT__W_buffer
            [1U][7U];
        __Vdly__pe_top__DOT__W[1U] = (((1U <= vlSelf->pe_top__DOT__X_count) 
                                       & (0x13U > vlSelf->pe_top__DOT__X_count))
                                       ? (((0U == (0x1fU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(1U)) 
                                                      << 5U)))
                                            ? 0U : 
                                           (__Vtemp_h3b5b94e0__0[
                                            (((IData)(0x1fU) 
                                              + (0xffU 
                                                 & ((vlSelf->pe_top__DOT__X_count 
                                                     - (IData)(1U)) 
                                                    << 5U))) 
                                             >> 5U)] 
                                            << ((IData)(0x20U) 
                                                - (0x1fU 
                                                   & ((vlSelf->pe_top__DOT__X_count 
                                                       - (IData)(1U)) 
                                                      << 5U))))) 
                                          | (__Vtemp_h3b5b94e0__0[
                                             (7U & 
                                              (vlSelf->pe_top__DOT__X_count 
                                               - (IData)(1U)))] 
                                             >> (0x1fU 
                                                 & ((vlSelf->pe_top__DOT__X_count 
                                                     - (IData)(1U)) 
                                                    << 5U))))
                                       : 0U);
        vlSelf->pe_top__DOT__b = 2U;
        if (VL_UNLIKELY((0xaU >= vlSelf->pe_top__DOT__X_count))) {
            VL_WRITEF("Cycle %0#: X = ",32,vlSelf->pe_top__DOT__X_count);
            vlSelf->pe_top__DOT__a = 0xcU;
            vlSelf->pe_top__DOT__b = 2U;
            VL_WRITEF("%08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x \nCycle %0#: W = %08x %08x \n",
                      32,vlSelf->pe_top__DOT__X[0U],
                      32,vlSelf->pe_top__DOT__X[1U],
                      32,vlSelf->pe_top__DOT__X[2U],
                      32,vlSelf->pe_top__DOT__X[3U],
                      32,vlSelf->pe_top__DOT__X[4U],
                      32,vlSelf->pe_top__DOT__X[5U],
                      32,vlSelf->pe_top__DOT__X[6U],
                      32,vlSelf->pe_top__DOT__X[7U],
                      32,vlSelf->pe_top__DOT__X[8U],
                      32,vlSelf->pe_top__DOT__X[9U],
                      32,vlSelf->pe_top__DOT__X[0xaU],
                      32,vlSelf->pe_top__DOT__X[0xbU],
                      32,vlSelf->pe_top__DOT__X_count,
                      32,vlSelf->pe_top__DOT__W[0U],
                      32,vlSelf->pe_top__DOT__W[1U]);
        }
    } else {
        __Vdly__pe_top__DOT__X[0U] = 0U;
        __Vdly__pe_top__DOT__X[1U] = 0U;
        __Vdly__pe_top__DOT__X[2U] = 0U;
        __Vdly__pe_top__DOT__X[3U] = 0U;
        __Vdly__pe_top__DOT__X[4U] = 0U;
        __Vdly__pe_top__DOT__X[5U] = 0U;
        __Vdly__pe_top__DOT__X[6U] = 0U;
        __Vdly__pe_top__DOT__X[7U] = 0U;
        __Vdly__pe_top__DOT__X[8U] = 0U;
        __Vdly__pe_top__DOT__X[9U] = 0U;
        __Vdly__pe_top__DOT__X[0xaU] = 0U;
        __Vdly__pe_top__DOT__X[0xbU] = 0U;
        __Vdly__pe_top__DOT__X[0xcU] = 0U;
        __Vdly__pe_top__DOT__X[0xdU] = 0U;
        __Vdly__pe_top__DOT__X[0xeU] = 0U;
        __Vdly__pe_top__DOT__X[0xfU] = 0U;
        __Vdly__pe_top__DOT__X[0x10U] = 0U;
        __Vdly__pe_top__DOT__X[0x11U] = 0U;
        __Vdly__pe_top__DOT__X[0x12U] = 0U;
        __Vdly__pe_top__DOT__X[0x13U] = 0U;
        __Vdly__pe_top__DOT__X[0x14U] = 0U;
        __Vdly__pe_top__DOT__X[0x15U] = 0U;
        __Vdly__pe_top__DOT__X[0x16U] = 0U;
        __Vdly__pe_top__DOT__X[0x17U] = 0U;
        __Vdly__pe_top__DOT__W[0U] = 0U;
        __Vdly__pe_top__DOT__W[1U] = 0U;
        __Vdly__pe_top__DOT__W[2U] = 0U;
        __Vdly__pe_top__DOT__W[3U] = 0U;
        __Vdly__pe_top__DOT__W[4U] = 0U;
        __Vdly__pe_top__DOT__W[5U] = 0U;
        __Vdly__pe_top__DOT__W[6U] = 0U;
        __Vdly__pe_top__DOT__W[7U] = 0U;
        __Vdly__pe_top__DOT__X_count = 0U;
    }
    vlSelf->pe_top__DOT__X_count = __Vdly__pe_top__DOT__X_count;
    vlSelf->pe_top__DOT__X[0U] = __Vdly__pe_top__DOT__X[0U];
    vlSelf->pe_top__DOT__X[1U] = __Vdly__pe_top__DOT__X[1U];
    vlSelf->pe_top__DOT__X[2U] = __Vdly__pe_top__DOT__X[2U];
    vlSelf->pe_top__DOT__X[3U] = __Vdly__pe_top__DOT__X[3U];
    vlSelf->pe_top__DOT__X[4U] = __Vdly__pe_top__DOT__X[4U];
    vlSelf->pe_top__DOT__X[5U] = __Vdly__pe_top__DOT__X[5U];
    vlSelf->pe_top__DOT__X[6U] = __Vdly__pe_top__DOT__X[6U];
    vlSelf->pe_top__DOT__X[7U] = __Vdly__pe_top__DOT__X[7U];
    vlSelf->pe_top__DOT__X[8U] = __Vdly__pe_top__DOT__X[8U];
    vlSelf->pe_top__DOT__X[9U] = __Vdly__pe_top__DOT__X[9U];
    vlSelf->pe_top__DOT__X[0xaU] = __Vdly__pe_top__DOT__X[0xaU];
    vlSelf->pe_top__DOT__X[0xbU] = __Vdly__pe_top__DOT__X[0xbU];
    vlSelf->pe_top__DOT__X[0xcU] = __Vdly__pe_top__DOT__X[0xcU];
    vlSelf->pe_top__DOT__X[0xdU] = __Vdly__pe_top__DOT__X[0xdU];
    vlSelf->pe_top__DOT__X[0xeU] = __Vdly__pe_top__DOT__X[0xeU];
    vlSelf->pe_top__DOT__X[0xfU] = __Vdly__pe_top__DOT__X[0xfU];
    vlSelf->pe_top__DOT__X[0x10U] = __Vdly__pe_top__DOT__X[0x10U];
    vlSelf->pe_top__DOT__X[0x11U] = __Vdly__pe_top__DOT__X[0x11U];
    vlSelf->pe_top__DOT__X[0x12U] = __Vdly__pe_top__DOT__X[0x12U];
    vlSelf->pe_top__DOT__X[0x13U] = __Vdly__pe_top__DOT__X[0x13U];
    vlSelf->pe_top__DOT__X[0x14U] = __Vdly__pe_top__DOT__X[0x14U];
    vlSelf->pe_top__DOT__X[0x15U] = __Vdly__pe_top__DOT__X[0x15U];
    vlSelf->pe_top__DOT__X[0x16U] = __Vdly__pe_top__DOT__X[0x16U];
    vlSelf->pe_top__DOT__X[0x17U] = __Vdly__pe_top__DOT__X[0x17U];
    vlSelf->pe_top__DOT__W[0U] = __Vdly__pe_top__DOT__W[0U];
    vlSelf->pe_top__DOT__W[1U] = __Vdly__pe_top__DOT__W[1U];
    vlSelf->pe_top__DOT__W[2U] = __Vdly__pe_top__DOT__W[2U];
    vlSelf->pe_top__DOT__W[3U] = __Vdly__pe_top__DOT__W[3U];
    vlSelf->pe_top__DOT__W[4U] = __Vdly__pe_top__DOT__W[4U];
    vlSelf->pe_top__DOT__W[5U] = __Vdly__pe_top__DOT__W[5U];
    vlSelf->pe_top__DOT__W[6U] = __Vdly__pe_top__DOT__W[6U];
    vlSelf->pe_top__DOT__W[7U] = __Vdly__pe_top__DOT__W[7U];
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
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__fn_s;
    __Vdly__pe_top__DOT__im2col__DOT__fn_s = 0;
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
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__ch_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__ow_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ow_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__oh_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0;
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
    CData/*0:0*/ __Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0;
    __Vdlyvset__pe_top__DOT__im2col__DOT__feature_map__v0 = 0;
    CData/*0:0*/ __Vdly__pe_top__DOT__im2col__DOT__c_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__w_cnt = 0;
    CData/*1:0*/ __Vdly__pe_top__DOT__im2col__DOT__h_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__h_cnt = 0;
    // Body
    __Vdly__pe_top__DOT__im2col__DOT__h_cnt = vlSelf->pe_top__DOT__im2col__DOT__h_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__w_cnt = vlSelf->pe_top__DOT__im2col__DOT__w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__c_cnt = vlSelf->pe_top__DOT__im2col__DOT__c_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = vlSelf->pe_top__DOT__im2col__DOT__oh_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ow_cnt = vlSelf->pe_top__DOT__im2col__DOT__ow_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_cnt = vlSelf->pe_top__DOT__im2col__DOT__ch_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fh_cnt = vlSelf->pe_top__DOT__im2col__DOT__fh_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fw_cnt = vlSelf->pe_top__DOT__im2col__DOT__fw_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fn_w = vlSelf->pe_top__DOT__im2col__DOT__fn_w;
    __Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt = vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt = vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg;
    vlSelf->__Vdly__pe_top__DOT__im2col_done = vlSelf->pe_top__DOT__im2col_done;
    __Vdly__pe_top__DOT__im2col__DOT__fn_s = vlSelf->pe_top__DOT__im2col__DOT__fn_s;
    __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt = vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt;
    __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt = vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt;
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
                    if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt))) {
                        __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt = 0U;
                        if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt))) {
                            __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt = 0U;
                            if (vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt) {
                                __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0U;
                                if (vlSelf->pe_top__DOT__im2col__DOT__fn_s) {
                                    __Vdly__pe_top__DOT__im2col__DOT__fn_s = 0U;
                                    vlSelf->__Vdly__pe_top__DOT__im2col_done = 1U;
                                    vlSelf->pe_top__DOT__mem_wr_en = 0U;
                                    __Vdly__pe_top__DOT__im2col__DOT__state = 5U;
                                } else {
                                    __Vdly__pe_top__DOT__im2col__DOT__fn_s 
                                        = (1U & ((IData)(1U) 
                                                 + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fn_s)));
                                    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                        = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                }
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
                                = ((IData)(1U) + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                        }
                    } else {
                        __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt 
                            = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt)));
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
                          2,vlSelf->pe_top__DOT__im2col__DOT__ow_cnt,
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
                        if (vlSelf->pe_top__DOT__im2col__DOT__ch_cnt) {
                            __Vdly__pe_top__DOT__im2col__DOT__ch_cnt = 0U;
                            if ((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt))) {
                                __Vdly__pe_top__DOT__im2col__DOT__ow_cnt = 0U;
                                if ((2U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt))) {
                                    __Vdly__pe_top__DOT__im2col__DOT__oh_cnt = 0U;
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
                                    __Vdly__pe_top__DOT__im2col__DOT__oh_cnt 
                                        = (3U & ((IData)(1U) 
                                                 + (IData)(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt)));
                                    __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                        = ((IData)(1U) 
                                           + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                                }
                            } else {
                                __Vdly__pe_top__DOT__im2col__DOT__ow_cnt 
                                    = (3U & ((IData)(1U) 
                                             + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt)));
                                __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg 
                                    = ((IData)(1U) 
                                       + vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg);
                            }
                        } else {
                            __Vdly__pe_top__DOT__im2col__DOT__ch_cnt 
                                = (1U & ((IData)(1U) 
                                         + (IData)(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt)));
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
            vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_hd1392156__0 
                = vlSelf->pe_top__DOT__data_rd;
            if (VL_LIKELY(((2U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__h_cnt)) 
                           & (0U >= (IData)(vlSelf->pe_top__DOT__im2col__DOT__n_cnt))))) {
                __Vdlyvval__pe_top__DOT__im2col__DOT__feature_map__v0 
                    = vlSelf->pe_top__DOT__im2col__DOT____Vlvbound_hd1392156__0;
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
                      2,vlSelf->pe_top__DOT__im2col__DOT__w_cnt,
                      1,(IData)(vlSelf->pe_top__DOT__im2col__DOT__c_cnt),
                      32,vlSelf->pe_top__DOT__data_rd);
            if (vlSelf->pe_top__DOT__im2col__DOT__c_cnt) {
                __Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0U;
                if ((3U == (IData)(vlSelf->pe_top__DOT__im2col__DOT__w_cnt))) {
                    __Vdly__pe_top__DOT__im2col__DOT__w_cnt = 0U;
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
                } else {
                    __Vdly__pe_top__DOT__im2col__DOT__w_cnt 
                        = (3U & ((IData)(1U) + (IData)(vlSelf->pe_top__DOT__im2col__DOT__w_cnt)));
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
        __Vdly__pe_top__DOT__im2col__DOT__fn_s = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg = 0x2000U;
        vlSelf->__Vdly__pe_top__DOT__im2col__DOT__addr_rd_reg = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__c_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fw_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt = 0U;
        __Vdly__pe_top__DOT__im2col__DOT__state = 0U;
        vlSelf->__Vdly__pe_top__DOT__im2col_done = 0U;
        vlSelf->pe_top__DOT__mem_wr_en = 0U;
        vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg = 0U;
    }
    vlSelf->pe_top__DOT__im2col__DOT__state = __Vdly__pe_top__DOT__im2col__DOT__state;
    vlSelf->pe_top__DOT__im2col__DOT__write_phase = __Vdly__pe_top__DOT__im2col__DOT__write_phase;
    vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt = __Vdly__pe_top__DOT__im2col__DOT__fw_s_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt = __Vdly__pe_top__DOT__im2col__DOT__fh_s_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt = __Vdly__pe_top__DOT__im2col__DOT__ch_s_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fn_s = __Vdly__pe_top__DOT__im2col__DOT__fn_s;
    vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg = __Vdly__pe_top__DOT__im2col__DOT__addr_wr_reg;
    vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt = __Vdly__pe_top__DOT__im2col__DOT__ch_w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt = __Vdly__pe_top__DOT__im2col__DOT__fw_w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt = __Vdly__pe_top__DOT__im2col__DOT__fh_w_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fn_w = __Vdly__pe_top__DOT__im2col__DOT__fn_w;
    vlSelf->pe_top__DOT__im2col__DOT__fw_cnt = __Vdly__pe_top__DOT__im2col__DOT__fw_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__fh_cnt = __Vdly__pe_top__DOT__im2col__DOT__fh_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ch_cnt = __Vdly__pe_top__DOT__im2col__DOT__ch_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__ow_cnt = __Vdly__pe_top__DOT__im2col__DOT__ow_cnt;
    vlSelf->pe_top__DOT__im2col__DOT__oh_cnt = __Vdly__pe_top__DOT__im2col__DOT__oh_cnt;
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
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v8) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v8), 
                        vlSelf->pe_top__DOT__W_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v8);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v9) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v9), 
                        vlSelf->pe_top__DOT__W_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v9);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v10) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v10), 
                        vlSelf->pe_top__DOT__W_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v10);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v11) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v11), 
                        vlSelf->pe_top__DOT__W_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v11);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v12) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v12), 
                        vlSelf->pe_top__DOT__W_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v12);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v13) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v13), 
                        vlSelf->pe_top__DOT__W_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v13);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v14) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v14), 
                        vlSelf->pe_top__DOT__W_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v14);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v15) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v15), 
                        vlSelf->pe_top__DOT__W_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v15);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v16) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v16), 
                        vlSelf->pe_top__DOT__W_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v16);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v17) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v17), 
                        vlSelf->pe_top__DOT__W_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v17);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v18) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v18), 
                        vlSelf->pe_top__DOT__W_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v18);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v19) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v19), 
                        vlSelf->pe_top__DOT__W_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v19);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v20) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v20), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v20);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v21) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v21), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v21);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v22) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v22), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v22);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v23) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v23), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v23);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v24) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v24), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xcU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v24);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v25) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v25), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xcU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v25);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v26) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v26), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xdU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v26);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v27) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v27), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xdU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v27);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v28) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v28), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xeU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v28);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v29) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v29), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xeU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v29);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v30) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v30), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xfU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v30);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v31) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v31), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0xfU], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v31);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v32) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v32), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0x10U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v32);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v33) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v33), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0x10U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v33);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v34) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v34), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0x11U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v34);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__W_buffer__v35) {
        VL_ASSIGNSEL_WI(256,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__W_buffer__v35), 
                        vlSelf->pe_top__DOT__W_buffer
                        [0x11U], vlSelf->__Vdlyvval__pe_top__DOT__W_buffer__v35);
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
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v3);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v4) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v4), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v4);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v5) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v5), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v5);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v6) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v6), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v6);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v7) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v7), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v7);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v8) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v8), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v8);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v9) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v9), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v9);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v10) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v10), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v10);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v11) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v11), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v11);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v12) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v12), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v12);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v13) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v13), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v13);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v14) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v14), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v14);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v15) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v15), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v15);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v16) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v16), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v16);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v17) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v17), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v17);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v18) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v18), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v18);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v19) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v19), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v19);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v20) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v20), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v20);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v21) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v21), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v21);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v22) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v22), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v22);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v23) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v23), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v23);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v24) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v24), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v24);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v25) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v25), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v25);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v26) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v26), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v26);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v27) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v27), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v27);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v28) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v28), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v28);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v29) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v29), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v29);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v30) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v30), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v30);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v31) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v31), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v31);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v32) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v32), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v32);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v33) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v33), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v33);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v34) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v34), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v34);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v35) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v35), 
                        vlSelf->pe_top__DOT__X_buffer
                        [1U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v35);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v36) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v36), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v36);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v37) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v37), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v37);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v38) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v38), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v38);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v39) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v39), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v39);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v40) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v40), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v40);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v41) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v41), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v41);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v42) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v42), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v42);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v43) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v43), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v43);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v44) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v44), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v44);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v45) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v45), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v45);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v46) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v46), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v46);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v47) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v47), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v47);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v48) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v48), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v48);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v49) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v49), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v49);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v50) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v50), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v50);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v51) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v51), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v51);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v52) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v52), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v52);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v53) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v53), 
                        vlSelf->pe_top__DOT__X_buffer
                        [2U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v53);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v54) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v54), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v54);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v55) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v55), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v55);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v56) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v56), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v56);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v57) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v57), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v57);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v58) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v58), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v58);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v59) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v59), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v59);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v60) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v60), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v60);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v61) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v61), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v61);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v62) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v62), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v62);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v63) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v63), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v63);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v64) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v64), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v64);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v65) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v65), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v65);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v66) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v66), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v66);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v67) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v67), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v67);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v68) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v68), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v68);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v69) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v69), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v69);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v70) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v70), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v70);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v71) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v71), 
                        vlSelf->pe_top__DOT__X_buffer
                        [3U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v71);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v72) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v72), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v72);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v73) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v73), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v73);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v74) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v74), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v74);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v75) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v75), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v75);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v76) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v76), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v76);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v77) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v77), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v77);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v78) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v78), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v78);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v79) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v79), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v79);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v80) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v80), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v80);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v81) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v81), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v81);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v82) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v82), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v82);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v83) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v83), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v83);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v84) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v84), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v84);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v85) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v85), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v85);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v86) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v86), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v86);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v87) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v87), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v87);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v88) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v88), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v88);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v89) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v89), 
                        vlSelf->pe_top__DOT__X_buffer
                        [4U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v89);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v90) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v90), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v90);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v91) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v91), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v91);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v92) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v92), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v92);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v93) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v93), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v93);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v94) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v94), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v94);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v95) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v95), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v95);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v96) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v96), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v96);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v97) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v97), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v97);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v98) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v98), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v98);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v99) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v99), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v99);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v100) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v100), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v100);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v101) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v101), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v101);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v102) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v102), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v102);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v103) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v103), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v103);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v104) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v104), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v104);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v105) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v105), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v105);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v106) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v106), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v106);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v107) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v107), 
                        vlSelf->pe_top__DOT__X_buffer
                        [5U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v107);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v108) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v108), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v108);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v109) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v109), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v109);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v110) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v110), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v110);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v111) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v111), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v111);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v112) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v112), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v112);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v113) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v113), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v113);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v114) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v114), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v114);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v115) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v115), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v115);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v116) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v116), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v116);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v117) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v117), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v117);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v118) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v118), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v118);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v119) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v119), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v119);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v120) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v120), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v120);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v121) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v121), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v121);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v122) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v122), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v122);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v123) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v123), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v123);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v124) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v124), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v124);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v125) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v125), 
                        vlSelf->pe_top__DOT__X_buffer
                        [6U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v125);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v126) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v126), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v126);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v127) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v127), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v127);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v128) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v128), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v128);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v129) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v129), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v129);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v130) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v130), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v130);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v131) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v131), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v131);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v132) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v132), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v132);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v133) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v133), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v133);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v134) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v134), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v134);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v135) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v135), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v135);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v136) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v136), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v136);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v137) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v137), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v137);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v138) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v138), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v138);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v139) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v139), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v139);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v140) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v140), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v140);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v141) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v141), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v141);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v142) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v142), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v142);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v143) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v143), 
                        vlSelf->pe_top__DOT__X_buffer
                        [7U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v143);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v144) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v144), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v144);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v145) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v145), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v145);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v146) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v146), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v146);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v147) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v147), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v147);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v148) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v148), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v148);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v149) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v149), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v149);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v150) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v150), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v150);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v151) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v151), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v151);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v152) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v152), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v152);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v153) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v153), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v153);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v154) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v154), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v154);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v155) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v155), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v155);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v156) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v156), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v156);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v157) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v157), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v157);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v158) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v158), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v158);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v159) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v159), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v159);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v160) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v160), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v160);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v161) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v161), 
                        vlSelf->pe_top__DOT__X_buffer
                        [8U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v161);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v162) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v162), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v162);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v163) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v163), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v163);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v164) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v164), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v164);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v165) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v165), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v165);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v166) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v166), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v166);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v167) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v167), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v167);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v168) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v168), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v168);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v169) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v169), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v169);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v170) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v170), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v170);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v171) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v171), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v171);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v172) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v172), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v172);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v173) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v173), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v173);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v174) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v174), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v174);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v175) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v175), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v175);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v176) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v176), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v176);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v177) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v177), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v177);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v178) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v178), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v178);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v179) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v179), 
                        vlSelf->pe_top__DOT__X_buffer
                        [9U], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v179);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v180) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v180), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v180);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v181) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v181), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v181);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v182) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v182), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v182);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v183) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v183), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v183);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v184) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v184), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v184);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v185) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v185), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v185);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v186) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v186), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v186);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v187) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v187), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v187);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v188) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v188), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v188);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v189) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v189), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v189);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v190) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v190), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v190);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v191) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v191), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v191);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v192) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v192), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v192);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v193) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v193), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v193);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v194) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v194), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v194);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v195) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v195), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v195);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v196) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v196), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v196);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v197) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v197), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xaU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v197);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v198) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v198), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v198);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v199) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v199), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v199);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v200) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v200), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v200);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v201) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v201), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v201);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v202) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v202), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v202);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v203) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v203), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v203);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v204) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v204), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v204);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v205) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v205), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v205);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v206) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v206), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v206);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v207) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v207), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v207);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v208) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v208), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v208);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v209) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v209), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v209);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v210) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v210), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v210);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v211) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v211), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v211);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v212) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v212), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v212);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v213) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v213), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v213);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v214) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v214), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v214);
    }
    if (vlSelf->__Vdlyvset__pe_top__DOT__X_buffer__v215) {
        VL_ASSIGNSEL_WI(768,32,(IData)(vlSelf->__Vdlyvlsb__pe_top__DOT__X_buffer__v215), 
                        vlSelf->pe_top__DOT__X_buffer
                        [0xbU], vlSelf->__Vdlyvval__pe_top__DOT__X_buffer__v215);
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
            vlSelf->pe_top__DOT__ph = 0x12U;
            VL_WRITEF("im2col[0][0] = %0x\n",32,vlSelf->pe_top__DOT__mem
                      [0x2000U]);
            vlSelf->__Vdly__pe_top__DOT__state = 2U;
            VL_WRITEF("im2col[0][1] = %0x\nim2col[0][2] = %0x\nim2col[0][3] = %0x\nim2col[0][4] = %0x\nim2col[0][5] = %0x\nim2col[0][6] = %0x\nim2col[0][7] = %0x\nim2col[0][8] = %0x\nim2col[0][9] = %0x\nim2col[0][10] = %0x\nim2col[0][11] = %0x\nim2col[1][0] = %0x\nim2col[1][1] = %0x\nim2col[1][2] = %0x\nim2col[1][3] = %0x\nim2col[1][4] = %0x\nim2col[1][5] = %0x\nim2col[1][6] = %0x\nim2col[1][7] = %0x\nim2col[1][8] = %0x\nim2col[1][9] = %0x\nim2col[1][10] = %0x\nim2col[1][11] = %0x\nim2col[2][0] = %0x\nim2col[2][1] = %0x\nim2col[2][2] = %0x\n",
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
            VL_WRITEF("im2col[2][3] = %0x\nim2col[2][4] = %0x\nim2col[2][5] = %0x\nim2col[2][6] = %0x\nim2col[2][7] = %0x\nim2col[2][8] = %0x\nim2col[2][9] = %0x\nim2col[2][10] = %0x\nim2col[2][11] = %0x\nim2col[3][0] = %0x\nim2col[3][1] = %0x\nim2col[3][2] = %0x\nim2col[3][3] = %0x\nim2col[3][4] = %0x\nim2col[3][5] = %0x\nim2col[3][6] = %0x\nim2col[3][7] = %0x\nim2col[3][8] = %0x\nim2col[3][9] = %0x\nim2col[3][10] = %0x\nim2col[3][11] = %0x\nim2col[4][0] = %0x\nim2col[4][1] = %0x\nim2col[4][2] = %0x\nim2col[4][3] = %0x\nim2col[4][4] = %0x\n",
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
                      32,vlSelf->pe_top__DOT__mem[0x2033U],
                      32,vlSelf->pe_top__DOT__mem[0x2034U]);
            VL_WRITEF("im2col[4][5] = %0x\nim2col[4][6] = %0x\nim2col[4][7] = %0x\nim2col[4][8] = %0x\nim2col[4][9] = %0x\nim2col[4][10] = %0x\nim2col[4][11] = %0x\nim2col[5][0] = %0x\nim2col[5][1] = %0x\nim2col[5][2] = %0x\nim2col[5][3] = %0x\nim2col[5][4] = %0x\nim2col[5][5] = %0x\nim2col[5][6] = %0x\nim2col[5][7] = %0x\nim2col[5][8] = %0x\nim2col[5][9] = %0x\nim2col[5][10] = %0x\nim2col[5][11] = %0x\nim2col[6][0] = %0x\nim2col[6][1] = %0x\nim2col[6][2] = %0x\nim2col[6][3] = %0x\nim2col[6][4] = %0x\nim2col[6][5] = %0x\nim2col[6][6] = %0x\n",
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
                      32,vlSelf->pe_top__DOT__mem[0x2048U],
                      32,vlSelf->pe_top__DOT__mem[0x2049U],
                      32,vlSelf->pe_top__DOT__mem[0x204aU],
                      32,vlSelf->pe_top__DOT__mem[0x204bU],
                      32,vlSelf->pe_top__DOT__mem[0x204cU],
                      32,vlSelf->pe_top__DOT__mem[0x204dU],
                      32,vlSelf->pe_top__DOT__mem[0x204eU]);
            VL_WRITEF("im2col[6][7] = %0x\nim2col[6][8] = %0x\nim2col[6][9] = %0x\nim2col[6][10] = %0x\nim2col[6][11] = %0x\nim2col[7][0] = %0x\nim2col[7][1] = %0x\nim2col[7][2] = %0x\nim2col[7][3] = %0x\nim2col[7][4] = %0x\nim2col[7][5] = %0x\nim2col[7][6] = %0x\nim2col[7][7] = %0x\nim2col[7][8] = %0x\nim2col[7][9] = %0x\nim2col[7][10] = %0x\nim2col[7][11] = %0x\nim2col[8][0] = %0x\nim2col[8][1] = %0x\nim2col[8][2] = %0x\nim2col[8][3] = %0x\nim2col[8][4] = %0x\nim2col[8][5] = %0x\nim2col[8][6] = %0x\nim2col[8][7] = %0x\nim2col[8][8] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x204fU],
                      32,vlSelf->pe_top__DOT__mem[0x2050U],
                      32,vlSelf->pe_top__DOT__mem[0x2051U],
                      32,vlSelf->pe_top__DOT__mem[0x2052U],
                      32,vlSelf->pe_top__DOT__mem[0x2053U],
                      32,vlSelf->pe_top__DOT__mem[0x2054U],
                      32,vlSelf->pe_top__DOT__mem[0x2055U],
                      32,vlSelf->pe_top__DOT__mem[0x2056U],
                      32,vlSelf->pe_top__DOT__mem[0x2057U],
                      32,vlSelf->pe_top__DOT__mem[0x2058U],
                      32,vlSelf->pe_top__DOT__mem[0x2059U],
                      32,vlSelf->pe_top__DOT__mem[0x205aU],
                      32,vlSelf->pe_top__DOT__mem[0x205bU],
                      32,vlSelf->pe_top__DOT__mem[0x205cU],
                      32,vlSelf->pe_top__DOT__mem[0x205dU],
                      32,vlSelf->pe_top__DOT__mem[0x205eU],
                      32,vlSelf->pe_top__DOT__mem[0x205fU],
                      32,vlSelf->pe_top__DOT__mem[0x2060U],
                      32,vlSelf->pe_top__DOT__mem[0x2061U],
                      32,vlSelf->pe_top__DOT__mem[0x2062U],
                      32,vlSelf->pe_top__DOT__mem[0x2063U],
                      32,vlSelf->pe_top__DOT__mem[0x2064U],
                      32,vlSelf->pe_top__DOT__mem[0x2065U],
                      32,vlSelf->pe_top__DOT__mem[0x2066U],
                      32,vlSelf->pe_top__DOT__mem[0x2067U],
                      32,vlSelf->pe_top__DOT__mem[0x2068U]);
            VL_WRITEF("im2col[8][9] = %0x\nim2col[8][10] = %0x\nim2col[8][11] = %0x\nim2col[9][0] = %0x\nim2col[9][1] = %0x\nim2col[9][2] = %0x\nim2col[9][3] = %0x\nim2col[9][4] = %0x\nim2col[9][5] = %0x\nim2col[9][6] = %0x\nim2col[9][7] = %0x\nim2col[9][8] = %0x\nim2col[9][9] = %0x\nim2col[9][10] = %0x\nim2col[9][11] = %0x\nim2col[10][0] = %0x\nim2col[10][1] = %0x\nim2col[10][2] = %0x\nim2col[10][3] = %0x\nim2col[10][4] = %0x\nim2col[10][5] = %0x\nim2col[10][6] = %0x\nim2col[10][7] = %0x\nim2col[10][8] = %0x\nim2col[10][9] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x2069U],
                      32,vlSelf->pe_top__DOT__mem[0x206aU],
                      32,vlSelf->pe_top__DOT__mem[0x206bU],
                      32,vlSelf->pe_top__DOT__mem[0x206cU],
                      32,vlSelf->pe_top__DOT__mem[0x206dU],
                      32,vlSelf->pe_top__DOT__mem[0x206eU],
                      32,vlSelf->pe_top__DOT__mem[0x206fU],
                      32,vlSelf->pe_top__DOT__mem[0x2070U],
                      32,vlSelf->pe_top__DOT__mem[0x2071U],
                      32,vlSelf->pe_top__DOT__mem[0x2072U],
                      32,vlSelf->pe_top__DOT__mem[0x2073U],
                      32,vlSelf->pe_top__DOT__mem[0x2074U],
                      32,vlSelf->pe_top__DOT__mem[0x2075U],
                      32,vlSelf->pe_top__DOT__mem[0x2076U],
                      32,vlSelf->pe_top__DOT__mem[0x2077U],
                      32,vlSelf->pe_top__DOT__mem[0x2078U],
                      32,vlSelf->pe_top__DOT__mem[0x2079U],
                      32,vlSelf->pe_top__DOT__mem[0x207aU],
                      32,vlSelf->pe_top__DOT__mem[0x207bU],
                      32,vlSelf->pe_top__DOT__mem[0x207cU],
                      32,vlSelf->pe_top__DOT__mem[0x207dU],
                      32,vlSelf->pe_top__DOT__mem[0x207eU],
                      32,vlSelf->pe_top__DOT__mem[0x207fU],
                      32,vlSelf->pe_top__DOT__mem[0x2080U],
                      32,vlSelf->pe_top__DOT__mem[0x2081U]);
            VL_WRITEF("im2col[10][10] = %0x\nim2col[10][11] = %0x\nim2col[11][0] = %0x\nim2col[11][1] = %0x\nim2col[11][2] = %0x\nim2col[11][3] = %0x\nim2col[11][4] = %0x\nim2col[11][5] = %0x\nim2col[11][6] = %0x\nim2col[11][7] = %0x\nim2col[11][8] = %0x\nim2col[11][9] = %0x\nim2col[11][10] = %0x\nim2col[11][11] = %0x\nim2col[12][0] = %0x\nim2col[12][1] = %0x\nim2col[12][2] = %0x\nim2col[12][3] = %0x\nim2col[12][4] = %0x\nim2col[12][5] = %0x\nim2col[12][6] = %0x\nim2col[12][7] = %0x\nim2col[12][8] = %0x\nim2col[12][9] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x2082U],
                      32,vlSelf->pe_top__DOT__mem[0x2083U],
                      32,vlSelf->pe_top__DOT__mem[0x2084U],
                      32,vlSelf->pe_top__DOT__mem[0x2085U],
                      32,vlSelf->pe_top__DOT__mem[0x2086U],
                      32,vlSelf->pe_top__DOT__mem[0x2087U],
                      32,vlSelf->pe_top__DOT__mem[0x2088U],
                      32,vlSelf->pe_top__DOT__mem[0x2089U],
                      32,vlSelf->pe_top__DOT__mem[0x208aU],
                      32,vlSelf->pe_top__DOT__mem[0x208bU],
                      32,vlSelf->pe_top__DOT__mem[0x208cU],
                      32,vlSelf->pe_top__DOT__mem[0x208dU],
                      32,vlSelf->pe_top__DOT__mem[0x208eU],
                      32,vlSelf->pe_top__DOT__mem[0x208fU],
                      32,vlSelf->pe_top__DOT__mem[0x2090U],
                      32,vlSelf->pe_top__DOT__mem[0x2091U],
                      32,vlSelf->pe_top__DOT__mem[0x2092U],
                      32,vlSelf->pe_top__DOT__mem[0x2093U],
                      32,vlSelf->pe_top__DOT__mem[0x2094U],
                      32,vlSelf->pe_top__DOT__mem[0x2095U],
                      32,vlSelf->pe_top__DOT__mem[0x2096U],
                      32,vlSelf->pe_top__DOT__mem[0x2097U],
                      32,vlSelf->pe_top__DOT__mem[0x2098U],
                      32,vlSelf->pe_top__DOT__mem[0x2099U]);
            VL_WRITEF("im2col[12][10] = %0x\nim2col[12][11] = %0x\nim2col[13][0] = %0x\nim2col[13][1] = %0x\nim2col[13][2] = %0x\nim2col[13][3] = %0x\nim2col[13][4] = %0x\nim2col[13][5] = %0x\nim2col[13][6] = %0x\nim2col[13][7] = %0x\nim2col[13][8] = %0x\nim2col[13][9] = %0x\nim2col[13][10] = %0x\nim2col[13][11] = %0x\nim2col[14][0] = %0x\nim2col[14][1] = %0x\nim2col[14][2] = %0x\nim2col[14][3] = %0x\nim2col[14][4] = %0x\nim2col[14][5] = %0x\nim2col[14][6] = %0x\nim2col[14][7] = %0x\nim2col[14][8] = %0x\nim2col[14][9] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x209aU],
                      32,vlSelf->pe_top__DOT__mem[0x209bU],
                      32,vlSelf->pe_top__DOT__mem[0x209cU],
                      32,vlSelf->pe_top__DOT__mem[0x209dU],
                      32,vlSelf->pe_top__DOT__mem[0x209eU],
                      32,vlSelf->pe_top__DOT__mem[0x209fU],
                      32,vlSelf->pe_top__DOT__mem[0x20a0U],
                      32,vlSelf->pe_top__DOT__mem[0x20a1U],
                      32,vlSelf->pe_top__DOT__mem[0x20a2U],
                      32,vlSelf->pe_top__DOT__mem[0x20a3U],
                      32,vlSelf->pe_top__DOT__mem[0x20a4U],
                      32,vlSelf->pe_top__DOT__mem[0x20a5U],
                      32,vlSelf->pe_top__DOT__mem[0x20a6U],
                      32,vlSelf->pe_top__DOT__mem[0x20a7U],
                      32,vlSelf->pe_top__DOT__mem[0x20a8U],
                      32,vlSelf->pe_top__DOT__mem[0x20a9U],
                      32,vlSelf->pe_top__DOT__mem[0x20aaU],
                      32,vlSelf->pe_top__DOT__mem[0x20abU],
                      32,vlSelf->pe_top__DOT__mem[0x20acU],
                      32,vlSelf->pe_top__DOT__mem[0x20adU],
                      32,vlSelf->pe_top__DOT__mem[0x20aeU],
                      32,vlSelf->pe_top__DOT__mem[0x20afU],
                      32,vlSelf->pe_top__DOT__mem[0x20b0U],
                      32,vlSelf->pe_top__DOT__mem[0x20b1U]);
            VL_WRITEF("im2col[14][10] = %0x\nim2col[14][11] = %0x\nim2col[15][0] = %0x\nim2col[15][1] = %0x\nim2col[15][2] = %0x\nim2col[15][3] = %0x\nim2col[15][4] = %0x\nim2col[15][5] = %0x\nim2col[15][6] = %0x\nim2col[15][7] = %0x\nim2col[15][8] = %0x\nim2col[15][9] = %0x\nim2col[15][10] = %0x\nim2col[15][11] = %0x\nim2col[16][0] = %0x\nim2col[16][1] = %0x\nim2col[16][2] = %0x\nim2col[16][3] = %0x\nim2col[16][4] = %0x\nim2col[16][5] = %0x\nim2col[16][6] = %0x\nim2col[16][7] = %0x\nim2col[16][8] = %0x\nim2col[16][9] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x20b2U],
                      32,vlSelf->pe_top__DOT__mem[0x20b3U],
                      32,vlSelf->pe_top__DOT__mem[0x20b4U],
                      32,vlSelf->pe_top__DOT__mem[0x20b5U],
                      32,vlSelf->pe_top__DOT__mem[0x20b6U],
                      32,vlSelf->pe_top__DOT__mem[0x20b7U],
                      32,vlSelf->pe_top__DOT__mem[0x20b8U],
                      32,vlSelf->pe_top__DOT__mem[0x20b9U],
                      32,vlSelf->pe_top__DOT__mem[0x20baU],
                      32,vlSelf->pe_top__DOT__mem[0x20bbU],
                      32,vlSelf->pe_top__DOT__mem[0x20bcU],
                      32,vlSelf->pe_top__DOT__mem[0x20bdU],
                      32,vlSelf->pe_top__DOT__mem[0x20beU],
                      32,vlSelf->pe_top__DOT__mem[0x20bfU],
                      32,vlSelf->pe_top__DOT__mem[0x20c0U],
                      32,vlSelf->pe_top__DOT__mem[0x20c1U],
                      32,vlSelf->pe_top__DOT__mem[0x20c2U],
                      32,vlSelf->pe_top__DOT__mem[0x20c3U],
                      32,vlSelf->pe_top__DOT__mem[0x20c4U],
                      32,vlSelf->pe_top__DOT__mem[0x20c5U],
                      32,vlSelf->pe_top__DOT__mem[0x20c6U],
                      32,vlSelf->pe_top__DOT__mem[0x20c7U],
                      32,vlSelf->pe_top__DOT__mem[0x20c8U],
                      32,vlSelf->pe_top__DOT__mem[0x20c9U]);
            VL_WRITEF("im2col[16][10] = %0x\nim2col[16][11] = %0x\nim2col[17][0] = %0x\nim2col[17][1] = %0x\nim2col[17][2] = %0x\nim2col[17][3] = %0x\nim2col[17][4] = %0x\nim2col[17][5] = %0x\nim2col[17][6] = %0x\nim2col[17][7] = %0x\nim2col[17][8] = %0x\nim2col[17][9] = %0x\nim2col[17][10] = %0x\nim2col[17][11] = %0x\nCompleted writing weight. Dumping contents:\nweight[0][0] = %0x\nweight[0][1] = %0x\nweight[1][0] = %0x\nweight[1][1] = %0x\nweight[2][0] = %0x\nweight[2][1] = %0x\nweight[3][0] = %0x\nweight[3][1] = %0x\nweight[4][0] = %0x\n",
                      32,vlSelf->pe_top__DOT__mem[0x20caU],
                      32,vlSelf->pe_top__DOT__mem[0x20cbU],
                      32,vlSelf->pe_top__DOT__mem[0x20ccU],
                      32,vlSelf->pe_top__DOT__mem[0x20cdU],
                      32,vlSelf->pe_top__DOT__mem[0x20ceU],
                      32,vlSelf->pe_top__DOT__mem[0x20cfU],
                      32,vlSelf->pe_top__DOT__mem[0x20d0U],
                      32,vlSelf->pe_top__DOT__mem[0x20d1U],
                      32,vlSelf->pe_top__DOT__mem[0x20d2U],
                      32,vlSelf->pe_top__DOT__mem[0x20d3U],
                      32,vlSelf->pe_top__DOT__mem[0x20d4U],
                      32,vlSelf->pe_top__DOT__mem[0x20d5U],
                      32,vlSelf->pe_top__DOT__mem[0x20d6U],
                      32,vlSelf->pe_top__DOT__mem[0x20d7U],
                      32,vlSelf->pe_top__DOT__mem[0x1000U],
                      32,vlSelf->pe_top__DOT__mem[0x1001U],
                      32,vlSelf->pe_top__DOT__mem[0x1002U],
                      32,vlSelf->pe_top__DOT__mem[0x1003U],
                      32,vlSelf->pe_top__DOT__mem[0x1004U],
                      32,vlSelf->pe_top__DOT__mem[0x1005U],
                      32,vlSelf->pe_top__DOT__mem[0x1006U],
                      32,vlSelf->pe_top__DOT__mem[0x1007U],
                      32,vlSelf->pe_top__DOT__mem[0x1008U]);
            VL_WRITEF("weight[4][1] = %0x\nweight[5][0] = %0x\nweight[5][1] = %0x\nweight[6][0] = %0x\nweight[6][1] = %0x\nweight[7][0] = %0x\nweight[7][1] = %0x\nweight[8][0] = %0x\nweight[8][1] = %0x\nweight[9][0] = %0x\nweight[9][1] = %0x\nweight[10][0] = %0x\nweight[10][1] = %0x\nweight[11][0] = %0x\nweight[11][1] = %0x\nweight[12][0] = %0x\nweight[12][1] = %0x\nweight[13][0] = %0x\nweight[13][1] = %0x\nweight[14][0] = %0x\nweight[14][1] = %0x\nweight[15][0] = %0x\nweight[15][1] = %0x\nweight[16][0] = %0x\nweight[16][1] = %0x\n",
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
                      32,vlSelf->pe_top__DOT__mem[0x101bU],
                      32,vlSelf->pe_top__DOT__mem[0x101cU],
                      32,vlSelf->pe_top__DOT__mem[0x101dU],
                      32,vlSelf->pe_top__DOT__mem[0x101eU],
                      32,vlSelf->pe_top__DOT__mem[0x101fU],
                      32,vlSelf->pe_top__DOT__mem[0x1020U],
                      32,vlSelf->pe_top__DOT__mem[0x1021U]);
            VL_WRITEF("weight[17][0] = %0x\nweight[17][1] = %0x\n",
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
