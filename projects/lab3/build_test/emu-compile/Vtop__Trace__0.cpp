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
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[1U])) {
        bufp->chgWData(oldp+0,(vlSelf->pe_top__DOT__X),768);
        bufp->chgWData(oldp+24,(vlSelf->pe_top__DOT__W),256);
        bufp->chgIData(oldp+32,(vlSelf->pe_top__DOT__X_count),32);
        bufp->chgIData(oldp+33,(vlSelf->pe_top__DOT__a),32);
        bufp->chgIData(oldp+34,(vlSelf->pe_top__DOT__b),32);
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[2U])) {
        bufp->chgIData(oldp+35,(vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg),32);
        bufp->chgIData(oldp+36,(vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg),32);
        bufp->chgBit(oldp+37,(vlSelf->pe_top__DOT__mem_wr_en));
        bufp->chgIData(oldp+38,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][0U][0U]),32);
        bufp->chgIData(oldp+39,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][0U][1U]),32);
        bufp->chgIData(oldp+40,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][1U][0U]),32);
        bufp->chgIData(oldp+41,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][1U][1U]),32);
        bufp->chgIData(oldp+42,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][2U][0U]),32);
        bufp->chgIData(oldp+43,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][2U][1U]),32);
        bufp->chgIData(oldp+44,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][3U][0U]),32);
        bufp->chgIData(oldp+45,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][3U][1U]),32);
        bufp->chgIData(oldp+46,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][0U][0U]),32);
        bufp->chgIData(oldp+47,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][0U][1U]),32);
        bufp->chgIData(oldp+48,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][1U][0U]),32);
        bufp->chgIData(oldp+49,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][1U][1U]),32);
        bufp->chgIData(oldp+50,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][2U][0U]),32);
        bufp->chgIData(oldp+51,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][2U][1U]),32);
        bufp->chgIData(oldp+52,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][3U][0U]),32);
        bufp->chgIData(oldp+53,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][3U][1U]),32);
        bufp->chgIData(oldp+54,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][0U][0U]),32);
        bufp->chgIData(oldp+55,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][0U][1U]),32);
        bufp->chgIData(oldp+56,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][1U][0U]),32);
        bufp->chgIData(oldp+57,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][1U][1U]),32);
        bufp->chgIData(oldp+58,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][2U][0U]),32);
        bufp->chgIData(oldp+59,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][2U][1U]),32);
        bufp->chgIData(oldp+60,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][3U][0U]),32);
        bufp->chgIData(oldp+61,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][3U][1U]),32);
        bufp->chgBit(oldp+62,(vlSelf->pe_top__DOT__im2col__DOT__n_cnt));
        bufp->chgCData(oldp+63,(vlSelf->pe_top__DOT__im2col__DOT__h_cnt),2);
        bufp->chgCData(oldp+64,(vlSelf->pe_top__DOT__im2col__DOT__w_cnt),2);
        bufp->chgBit(oldp+65,(vlSelf->pe_top__DOT__im2col__DOT__c_cnt));
        bufp->chgBit(oldp+66,(vlSelf->pe_top__DOT__im2col__DOT__n_s));
        bufp->chgCData(oldp+67,(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt),2);
        bufp->chgCData(oldp+68,(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt),2);
        bufp->chgCData(oldp+69,(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),2);
        bufp->chgCData(oldp+70,(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt),2);
        bufp->chgBit(oldp+71,(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt));
        bufp->chgCData(oldp+72,(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt),2);
        bufp->chgCData(oldp+73,(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt),2);
        bufp->chgBit(oldp+74,(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt));
        bufp->chgBit(oldp+75,(vlSelf->pe_top__DOT__im2col__DOT__fn_w));
        bufp->chgBit(oldp+76,(vlSelf->pe_top__DOT__im2col__DOT__fn_s));
        bufp->chgCData(oldp+77,(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt),2);
        bufp->chgCData(oldp+78,(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt),2);
        bufp->chgBit(oldp+79,(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt));
        bufp->chgCData(oldp+80,(vlSelf->pe_top__DOT__im2col__DOT__state),3);
        bufp->chgCData(oldp+81,(vlSelf->pe_top__DOT__im2col__DOT__write_phase),2);
        bufp->chgIData(oldp+82,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h),32);
        bufp->chgIData(oldp+83,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w),32);
        bufp->chgIData(oldp+84,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val),32);
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[3U])) {
        bufp->chgWData(oldp+85,(vlSelf->pe_top__DOT__X_buffer[0]),768);
        bufp->chgWData(oldp+109,(vlSelf->pe_top__DOT__X_buffer[1]),768);
        bufp->chgWData(oldp+133,(vlSelf->pe_top__DOT__X_buffer[2]),768);
        bufp->chgWData(oldp+157,(vlSelf->pe_top__DOT__X_buffer[3]),768);
        bufp->chgWData(oldp+181,(vlSelf->pe_top__DOT__X_buffer[4]),768);
        bufp->chgWData(oldp+205,(vlSelf->pe_top__DOT__X_buffer[5]),768);
        bufp->chgWData(oldp+229,(vlSelf->pe_top__DOT__X_buffer[6]),768);
        bufp->chgWData(oldp+253,(vlSelf->pe_top__DOT__X_buffer[7]),768);
        bufp->chgWData(oldp+277,(vlSelf->pe_top__DOT__X_buffer[8]),768);
        bufp->chgWData(oldp+301,(vlSelf->pe_top__DOT__X_buffer[9]),768);
        bufp->chgWData(oldp+325,(vlSelf->pe_top__DOT__X_buffer[10]),768);
        bufp->chgWData(oldp+349,(vlSelf->pe_top__DOT__X_buffer[11]),768);
        bufp->chgWData(oldp+373,(vlSelf->pe_top__DOT__X_buffer[12]),768);
        bufp->chgWData(oldp+397,(vlSelf->pe_top__DOT__X_buffer[13]),768);
        bufp->chgWData(oldp+421,(vlSelf->pe_top__DOT__X_buffer[14]),768);
        bufp->chgWData(oldp+445,(vlSelf->pe_top__DOT__X_buffer[15]),768);
        bufp->chgWData(oldp+469,(vlSelf->pe_top__DOT__X_buffer[16]),768);
        bufp->chgWData(oldp+493,(vlSelf->pe_top__DOT__X_buffer[17]),768);
        bufp->chgWData(oldp+517,(vlSelf->pe_top__DOT__W_buffer[0]),256);
        bufp->chgWData(oldp+525,(vlSelf->pe_top__DOT__W_buffer[1]),256);
        bufp->chgWData(oldp+533,(vlSelf->pe_top__DOT__W_buffer[2]),256);
        bufp->chgWData(oldp+541,(vlSelf->pe_top__DOT__W_buffer[3]),256);
        bufp->chgWData(oldp+549,(vlSelf->pe_top__DOT__W_buffer[4]),256);
        bufp->chgWData(oldp+557,(vlSelf->pe_top__DOT__W_buffer[5]),256);
        bufp->chgWData(oldp+565,(vlSelf->pe_top__DOT__W_buffer[6]),256);
        bufp->chgWData(oldp+573,(vlSelf->pe_top__DOT__W_buffer[7]),256);
        bufp->chgWData(oldp+581,(vlSelf->pe_top__DOT__W_buffer[8]),256);
        bufp->chgWData(oldp+589,(vlSelf->pe_top__DOT__W_buffer[9]),256);
        bufp->chgWData(oldp+597,(vlSelf->pe_top__DOT__W_buffer[10]),256);
        bufp->chgWData(oldp+605,(vlSelf->pe_top__DOT__W_buffer[11]),256);
        bufp->chgWData(oldp+613,(vlSelf->pe_top__DOT__W_buffer[12]),256);
        bufp->chgWData(oldp+621,(vlSelf->pe_top__DOT__W_buffer[13]),256);
        bufp->chgWData(oldp+629,(vlSelf->pe_top__DOT__W_buffer[14]),256);
        bufp->chgWData(oldp+637,(vlSelf->pe_top__DOT__W_buffer[15]),256);
        bufp->chgWData(oldp+645,(vlSelf->pe_top__DOT__W_buffer[16]),256);
        bufp->chgWData(oldp+653,(vlSelf->pe_top__DOT__W_buffer[17]),256);
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[4U])) {
        bufp->chgIData(oldp+661,(vlSelf->pe_top__DOT__data_rd),32);
        bufp->chgBit(oldp+662,(vlSelf->pe_top__DOT__rst_im2col));
        bufp->chgBit(oldp+663,(vlSelf->pe_top__DOT__rst_systolic));
        bufp->chgCData(oldp+664,(vlSelf->pe_top__DOT__state),2);
        bufp->chgBit(oldp+665,(vlSelf->pe_top__DOT__rst_n));
        bufp->chgCData(oldp+666,(vlSelf->pe_top__DOT__rst_cnt),2);
        bufp->chgIData(oldp+667,(vlSelf->pe_top__DOT__ph),32);
        bufp->chgIData(oldp+668,(vlSelf->pe_top__DOT__pc),32);
    }
    bufp->chgBit(oldp+669,(vlSelf->clk));
    bufp->chgIData(oldp+670,(vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg),32);
    bufp->chgBit(oldp+671,(vlSelf->pe_top__DOT__im2col_done));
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
    vlSymsp->TOP.__Vm_traceActivity[4U] = 0U;
}
