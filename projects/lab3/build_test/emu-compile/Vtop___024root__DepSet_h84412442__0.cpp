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
    vlSelf->__VactTriggered.at(4U) = ((0U != ((((((
                                                   ((vlSelf->pe_top__DOT__W[0U] 
                                                     ^ 
                                                     vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[0U]) 
                                                    | (vlSelf->pe_top__DOT__W[1U] 
                                                       ^ 
                                                       vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[1U])) 
                                                   | (vlSelf->pe_top__DOT__W[2U] 
                                                      ^ 
                                                      vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[2U])) 
                                                  | (vlSelf->pe_top__DOT__W[3U] 
                                                     ^ 
                                                     vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[3U])) 
                                                 | (vlSelf->pe_top__DOT__W[4U] 
                                                    ^ 
                                                    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[4U])) 
                                                | (vlSelf->pe_top__DOT__W[5U] 
                                                   ^ 
                                                   vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[5U])) 
                                               | (vlSelf->pe_top__DOT__W[6U] 
                                                  ^ 
                                                  vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[6U])) 
                                              | (vlSelf->pe_top__DOT__W[7U] 
                                                 ^ 
                                                 vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[7U]))) 
                                      | (0U != ((((
                                                   ((((((((((((((((((((vlSelf->pe_top__DOT__X[0U] 
                                                                       ^ 
                                                                       vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0U]) 
                                                                      | (vlSelf->pe_top__DOT__X[1U] 
                                                                         ^ 
                                                                         vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[1U])) 
                                                                     | (vlSelf->pe_top__DOT__X[2U] 
                                                                        ^ 
                                                                        vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[2U])) 
                                                                    | (vlSelf->pe_top__DOT__X[3U] 
                                                                       ^ 
                                                                       vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[3U])) 
                                                                   | (vlSelf->pe_top__DOT__X[4U] 
                                                                      ^ 
                                                                      vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[4U])) 
                                                                  | (vlSelf->pe_top__DOT__X[5U] 
                                                                     ^ 
                                                                     vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[5U])) 
                                                                 | (vlSelf->pe_top__DOT__X[6U] 
                                                                    ^ 
                                                                    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[6U])) 
                                                                | (vlSelf->pe_top__DOT__X[7U] 
                                                                   ^ 
                                                                   vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[7U])) 
                                                               | (vlSelf->pe_top__DOT__X[8U] 
                                                                  ^ 
                                                                  vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[8U])) 
                                                              | (vlSelf->pe_top__DOT__X[9U] 
                                                                 ^ 
                                                                 vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[9U])) 
                                                             | (vlSelf->pe_top__DOT__X[0xaU] 
                                                                ^ 
                                                                vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xaU])) 
                                                            | (vlSelf->pe_top__DOT__X[0xbU] 
                                                               ^ 
                                                               vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xbU])) 
                                                           | (vlSelf->pe_top__DOT__X[0xcU] 
                                                              ^ 
                                                              vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xcU])) 
                                                          | (vlSelf->pe_top__DOT__X[0xdU] 
                                                             ^ 
                                                             vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xdU])) 
                                                         | (vlSelf->pe_top__DOT__X[0xeU] 
                                                            ^ 
                                                            vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xeU])) 
                                                        | (vlSelf->pe_top__DOT__X[0xfU] 
                                                           ^ 
                                                           vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xfU])) 
                                                       | (vlSelf->pe_top__DOT__X[0x10U] 
                                                          ^ 
                                                          vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x10U])) 
                                                      | (vlSelf->pe_top__DOT__X[0x11U] 
                                                         ^ 
                                                         vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x11U])) 
                                                     | (vlSelf->pe_top__DOT__X[0x12U] 
                                                        ^ 
                                                        vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x12U])) 
                                                    | (vlSelf->pe_top__DOT__X[0x13U] 
                                                       ^ 
                                                       vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x13U])) 
                                                   | (vlSelf->pe_top__DOT__X[0x14U] 
                                                      ^ 
                                                      vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x14U])) 
                                                  | (vlSelf->pe_top__DOT__X[0x15U] 
                                                     ^ 
                                                     vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x15U])) 
                                                 | (vlSelf->pe_top__DOT__X[0x16U] 
                                                    ^ 
                                                    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x16U])) 
                                                | (vlSelf->pe_top__DOT__X[0x17U] 
                                                   ^ 
                                                   vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x17U]))));
    vlSelf->__Vtrigrprev__TOP__clk = vlSelf->clk;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__im2col_done 
        = vlSelf->pe_top__DOT__im2col_done;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_systolic 
        = vlSelf->pe_top__DOT__rst_systolic;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__rst_im2col 
        = vlSelf->pe_top__DOT__rst_im2col;
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[0U] = 
        vlSelf->pe_top__DOT__W[0U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[1U] = 
        vlSelf->pe_top__DOT__W[1U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[2U] = 
        vlSelf->pe_top__DOT__W[2U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[3U] = 
        vlSelf->pe_top__DOT__W[3U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[4U] = 
        vlSelf->pe_top__DOT__W[4U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[5U] = 
        vlSelf->pe_top__DOT__W[5U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[6U] = 
        vlSelf->pe_top__DOT__W[6U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__W[7U] = 
        vlSelf->pe_top__DOT__W[7U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0U] = 
        vlSelf->pe_top__DOT__X[0U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[1U] = 
        vlSelf->pe_top__DOT__X[1U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[2U] = 
        vlSelf->pe_top__DOT__X[2U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[3U] = 
        vlSelf->pe_top__DOT__X[3U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[4U] = 
        vlSelf->pe_top__DOT__X[4U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[5U] = 
        vlSelf->pe_top__DOT__X[5U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[6U] = 
        vlSelf->pe_top__DOT__X[6U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[7U] = 
        vlSelf->pe_top__DOT__X[7U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[8U] = 
        vlSelf->pe_top__DOT__X[8U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[9U] = 
        vlSelf->pe_top__DOT__X[9U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xaU] 
        = vlSelf->pe_top__DOT__X[0xaU];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xbU] 
        = vlSelf->pe_top__DOT__X[0xbU];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xcU] 
        = vlSelf->pe_top__DOT__X[0xcU];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xdU] 
        = vlSelf->pe_top__DOT__X[0xdU];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xeU] 
        = vlSelf->pe_top__DOT__X[0xeU];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0xfU] 
        = vlSelf->pe_top__DOT__X[0xfU];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x10U] 
        = vlSelf->pe_top__DOT__X[0x10U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x11U] 
        = vlSelf->pe_top__DOT__X[0x11U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x12U] 
        = vlSelf->pe_top__DOT__X[0x12U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x13U] 
        = vlSelf->pe_top__DOT__X[0x13U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x14U] 
        = vlSelf->pe_top__DOT__X[0x14U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x15U] 
        = vlSelf->pe_top__DOT__X[0x15U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x16U] 
        = vlSelf->pe_top__DOT__X[0x16U];
    vlSelf->__Vtrigrprev__TOP__pe_top__DOT__X[0x17U] 
        = vlSelf->pe_top__DOT__X[0x17U];
    if (VL_UNLIKELY((1U & (~ (IData)(vlSelf->__VactDidInit))))) {
        vlSelf->__VactDidInit = 1U;
        vlSelf->__VactTriggered.at(4U) = 1U;
    }
#ifdef VL_DEBUG
    if (VL_UNLIKELY(vlSymsp->_vm_contextp__->debug())) {
        Vtop___024root___dump_triggers__act(vlSelf);
    }
#endif
}
