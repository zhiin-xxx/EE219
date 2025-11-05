// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Tracing implementation internals
#include "verilated_vcd_c.h"
#include "Vtop__Syms.h"


void Vtop___024root__trace_chg_sub_0(Vtop___024root* vlSelf, VerilatedVcd::Buffer* bufp);

void Vtop___024root__trace_chg_top_0(void* voidSelf, VerilatedVcd::Buffer* bufp) {
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_chg_top_0\n"); );
    // Init
    Vtop___024root* const __restrict vlSelf VL_ATTR_UNUSED = static_cast<Vtop___024root*>(voidSelf);
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    if (VL_UNLIKELY(!vlSymsp->__Vm_activity)) return;
    // Body
    Vtop___024root__trace_chg_sub_0((&vlSymsp->TOP), bufp);
}

void Vtop___024root__trace_chg_sub_0(Vtop___024root* vlSelf, VerilatedVcd::Buffer* bufp) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_chg_sub_0\n"); );
    // Init
    uint32_t* const oldp VL_ATTR_UNUSED = bufp->oldp(vlSymsp->__Vm_baseCode + 1);
    // Body
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[0U])) {
        bufp->chgBit(oldp+0,(vlSelf->pe_top__DOT__im2col_done));
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[1U])) {
        bufp->chgWData(oldp+1,(vlSelf->pe_top__DOT__X),768);
        bufp->chgWData(oldp+25,(vlSelf->pe_top__DOT__W),256);
        bufp->chgIData(oldp+33,(vlSelf->pe_top__DOT__X_count),32);
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[2U])) {
        bufp->chgWData(oldp+34,(vlSelf->pe_top__DOT__X_buffer[0]),768);
        bufp->chgWData(oldp+58,(vlSelf->pe_top__DOT__X_buffer[1]),768);
        bufp->chgWData(oldp+82,(vlSelf->pe_top__DOT__X_buffer[2]),768);
        bufp->chgWData(oldp+106,(vlSelf->pe_top__DOT__X_buffer[3]),768);
        bufp->chgWData(oldp+130,(vlSelf->pe_top__DOT__W_buffer[0]),256);
        bufp->chgWData(oldp+138,(vlSelf->pe_top__DOT__W_buffer[1]),256);
        bufp->chgWData(oldp+146,(vlSelf->pe_top__DOT__W_buffer[2]),256);
        bufp->chgWData(oldp+154,(vlSelf->pe_top__DOT__W_buffer[3]),256);
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[3U])) {
        bufp->chgBit(oldp+162,(vlSelf->pe_top__DOT__rst_im2col));
        bufp->chgBit(oldp+163,(vlSelf->pe_top__DOT__rst_systolic));
        bufp->chgCData(oldp+164,(vlSelf->pe_top__DOT__state),2);
        bufp->chgBit(oldp+165,(vlSelf->pe_top__DOT__rst_n));
        bufp->chgCData(oldp+166,(vlSelf->pe_top__DOT__rst_cnt),2);
    }
    bufp->chgBit(oldp+167,(vlSelf->clk));
    bufp->chgIData(oldp+168,(vlSelf->pe_top__DOT__data_rd),32);
}

void Vtop___024root__trace_cleanup(void* voidSelf, VerilatedVcd* /*unused*/) {
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_cleanup\n"); );
    // Init
    Vtop___024root* const __restrict vlSelf VL_ATTR_UNUSED = static_cast<Vtop___024root*>(voidSelf);
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    // Body
    vlSymsp->__Vm_activity = false;
    vlSymsp->TOP.__Vm_traceActivity[0U] = 0U;
    vlSymsp->TOP.__Vm_traceActivity[1U] = 0U;
    vlSymsp->TOP.__Vm_traceActivity[2U] = 0U;
    vlSymsp->TOP.__Vm_traceActivity[3U] = 0U;
}
