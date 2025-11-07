// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Design implementation internals
// See Vtop.h for the primary calling header

#include "verilated.h"

#include "Vtop__Syms.h"
#include "Vtop___024root.h"

#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__act(Vtop___024root* vlSelf);
#endif  // VL_DEBUG

void Vtop___024root___eval_triggers__act(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_triggers__act\n"); );
    // Body
    vlSelf->__VactTriggered.at(0U) = ((IData)(vlSelf->clk) 
                                      & (~ (IData)(vlSelf->__Vtrigrprev__TOP__clk)));
    vlSelf->__VactTriggered.at(1U) = ((IData)(vlSelf->pe_top__DOT__im2col_done) 
                                      & (~ (IData)(vlSelf->__Vtrigrprev__TOP__pe_top__DOT__im2col_done)));
    vlSelf->__VactTriggered.at(2U) = (((IData)(vlSelf->clk) 
                                       & (~ (IData)(vlSelf->__Vtrigrprev__TOP__clk))) 
                                      | ((~ (IData)(vlSelf->pe_top__DOT__rst_systolic)) 
                                         & (IData)(vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_systolic)));
    vlSelf->__VactTriggered.at(3U) = (((IData)(vlSelf->clk) 
                                       & (~ (IData)(vlSelf->__Vtrigrprev__TOP__clk))) 
                                      | ((~ (IData)(vlSelf->pe_top__DOT__rst_im2col)) 
                                         & (IData)(vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_im2col)));
    vlSelf->__Vtrigrprev__TOP__clk = vlSelf->clk;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__im2col_done 
        = vlSelf->pe_top__DOT__im2col_done;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_systolic 
        = vlSelf->pe_top__DOT__rst_systolic;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_im2col 
        = vlSelf->pe_top__DOT__rst_im2col;
#ifdef VL_DEBUG
    if (VL_UNLIKELY(vlSymsp->_vm_contextp__->debug())) {
        Vtop___024root___dump_triggers__act(vlSelf);
    }
#endif
}
