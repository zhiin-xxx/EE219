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
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[2U])) {
        bufp->chgIData(oldp+33,(vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg),32);
        bufp->chgIData(oldp+34,(vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg),32);
        bufp->chgBit(oldp+35,(vlSelf->pe_top__DOT__mem_wr_en));
        bufp->chgIData(oldp+36,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][0U][0U]),32);
        bufp->chgIData(oldp+37,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][0U][1U]),32);
        bufp->chgIData(oldp+38,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][1U][0U]),32);
        bufp->chgIData(oldp+39,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][1U][1U]),32);
        bufp->chgIData(oldp+40,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][2U][0U]),32);
        bufp->chgIData(oldp+41,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][2U][1U]),32);
        bufp->chgIData(oldp+42,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][3U][0U]),32);
        bufp->chgIData(oldp+43,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][0U][3U][1U]),32);
        bufp->chgIData(oldp+44,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][0U][0U]),32);
        bufp->chgIData(oldp+45,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][0U][1U]),32);
        bufp->chgIData(oldp+46,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][1U][0U]),32);
        bufp->chgIData(oldp+47,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][1U][1U]),32);
        bufp->chgIData(oldp+48,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][2U][0U]),32);
        bufp->chgIData(oldp+49,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][2U][1U]),32);
        bufp->chgIData(oldp+50,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][3U][0U]),32);
        bufp->chgIData(oldp+51,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][1U][3U][1U]),32);
        bufp->chgIData(oldp+52,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][0U][0U]),32);
        bufp->chgIData(oldp+53,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][0U][1U]),32);
        bufp->chgIData(oldp+54,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][1U][0U]),32);
        bufp->chgIData(oldp+55,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][1U][1U]),32);
        bufp->chgIData(oldp+56,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][2U][0U]),32);
        bufp->chgIData(oldp+57,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][2U][1U]),32);
        bufp->chgIData(oldp+58,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][3U][0U]),32);
        bufp->chgIData(oldp+59,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                [0U][2U][3U][1U]),32);
        bufp->chgBit(oldp+60,(vlSelf->pe_top__DOT__im2col__DOT__n_cnt));
        bufp->chgCData(oldp+61,(vlSelf->pe_top__DOT__im2col__DOT__h_cnt),2);
        bufp->chgCData(oldp+62,(vlSelf->pe_top__DOT__im2col__DOT__w_cnt),2);
        bufp->chgBit(oldp+63,(vlSelf->pe_top__DOT__im2col__DOT__c_cnt));
        bufp->chgBit(oldp+64,(vlSelf->pe_top__DOT__im2col__DOT__n_s));
        bufp->chgCData(oldp+65,(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt),2);
        bufp->chgCData(oldp+66,(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt),2);
        bufp->chgCData(oldp+67,(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),2);
        bufp->chgCData(oldp+68,(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt),2);
        bufp->chgBit(oldp+69,(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt));
        bufp->chgCData(oldp+70,(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt),2);
        bufp->chgCData(oldp+71,(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt),2);
        bufp->chgBit(oldp+72,(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt));
        bufp->chgBit(oldp+73,(vlSelf->pe_top__DOT__im2col__DOT__fn_w));
        bufp->chgBit(oldp+74,(vlSelf->pe_top__DOT__im2col__DOT__fn_s));
        bufp->chgCData(oldp+75,(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt),2);
        bufp->chgCData(oldp+76,(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt),2);
        bufp->chgBit(oldp+77,(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt));
        bufp->chgCData(oldp+78,(vlSelf->pe_top__DOT__im2col__DOT__state),3);
        bufp->chgCData(oldp+79,(vlSelf->pe_top__DOT__im2col__DOT__write_phase),2);
        bufp->chgIData(oldp+80,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h),32);
        bufp->chgIData(oldp+81,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w),32);
        bufp->chgIData(oldp+82,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val),32);
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[3U])) {
        bufp->chgWData(oldp+83,(vlSelf->pe_top__DOT__X_buffer[0]),768);
        bufp->chgWData(oldp+107,(vlSelf->pe_top__DOT__X_buffer[1]),768);
        bufp->chgWData(oldp+131,(vlSelf->pe_top__DOT__X_buffer[2]),768);
        bufp->chgWData(oldp+155,(vlSelf->pe_top__DOT__X_buffer[3]),768);
        bufp->chgWData(oldp+179,(vlSelf->pe_top__DOT__X_buffer[4]),768);
        bufp->chgWData(oldp+203,(vlSelf->pe_top__DOT__X_buffer[5]),768);
        bufp->chgWData(oldp+227,(vlSelf->pe_top__DOT__X_buffer[6]),768);
        bufp->chgWData(oldp+251,(vlSelf->pe_top__DOT__X_buffer[7]),768);
        bufp->chgWData(oldp+275,(vlSelf->pe_top__DOT__X_buffer[8]),768);
        bufp->chgWData(oldp+299,(vlSelf->pe_top__DOT__X_buffer[9]),768);
        bufp->chgWData(oldp+323,(vlSelf->pe_top__DOT__X_buffer[10]),768);
        bufp->chgWData(oldp+347,(vlSelf->pe_top__DOT__X_buffer[11]),768);
        bufp->chgWData(oldp+371,(vlSelf->pe_top__DOT__X_buffer[12]),768);
        bufp->chgWData(oldp+395,(vlSelf->pe_top__DOT__X_buffer[13]),768);
        bufp->chgWData(oldp+419,(vlSelf->pe_top__DOT__X_buffer[14]),768);
        bufp->chgWData(oldp+443,(vlSelf->pe_top__DOT__X_buffer[15]),768);
        bufp->chgWData(oldp+467,(vlSelf->pe_top__DOT__X_buffer[16]),768);
        bufp->chgWData(oldp+491,(vlSelf->pe_top__DOT__X_buffer[17]),768);
        bufp->chgWData(oldp+515,(vlSelf->pe_top__DOT__W_buffer[0]),256);
        bufp->chgWData(oldp+523,(vlSelf->pe_top__DOT__W_buffer[1]),256);
        bufp->chgWData(oldp+531,(vlSelf->pe_top__DOT__W_buffer[2]),256);
        bufp->chgWData(oldp+539,(vlSelf->pe_top__DOT__W_buffer[3]),256);
        bufp->chgWData(oldp+547,(vlSelf->pe_top__DOT__W_buffer[4]),256);
        bufp->chgWData(oldp+555,(vlSelf->pe_top__DOT__W_buffer[5]),256);
        bufp->chgWData(oldp+563,(vlSelf->pe_top__DOT__W_buffer[6]),256);
        bufp->chgWData(oldp+571,(vlSelf->pe_top__DOT__W_buffer[7]),256);
        bufp->chgWData(oldp+579,(vlSelf->pe_top__DOT__W_buffer[8]),256);
        bufp->chgWData(oldp+587,(vlSelf->pe_top__DOT__W_buffer[9]),256);
        bufp->chgWData(oldp+595,(vlSelf->pe_top__DOT__W_buffer[10]),256);
        bufp->chgWData(oldp+603,(vlSelf->pe_top__DOT__W_buffer[11]),256);
        bufp->chgWData(oldp+611,(vlSelf->pe_top__DOT__W_buffer[12]),256);
        bufp->chgWData(oldp+619,(vlSelf->pe_top__DOT__W_buffer[13]),256);
        bufp->chgWData(oldp+627,(vlSelf->pe_top__DOT__W_buffer[14]),256);
        bufp->chgWData(oldp+635,(vlSelf->pe_top__DOT__W_buffer[15]),256);
        bufp->chgWData(oldp+643,(vlSelf->pe_top__DOT__W_buffer[16]),256);
        bufp->chgWData(oldp+651,(vlSelf->pe_top__DOT__W_buffer[17]),256);
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[4U])) {
        bufp->chgIData(oldp+659,(vlSelf->pe_top__DOT__data_rd),32);
        bufp->chgBit(oldp+660,(vlSelf->pe_top__DOT__rst_im2col));
        bufp->chgBit(oldp+661,(vlSelf->pe_top__DOT__rst_systolic));
        bufp->chgCData(oldp+662,(vlSelf->pe_top__DOT__state),2);
        bufp->chgBit(oldp+663,(vlSelf->pe_top__DOT__rst_n));
        bufp->chgCData(oldp+664,(vlSelf->pe_top__DOT__rst_cnt),2);
        bufp->chgIData(oldp+665,(vlSelf->pe_top__DOT__ph),32);
        bufp->chgIData(oldp+666,(vlSelf->pe_top__DOT__pc),32);
    }
    bufp->chgBit(oldp+667,(vlSelf->clk));
    bufp->chgIData(oldp+668,(vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg),32);
    bufp->chgBit(oldp+669,(vlSelf->pe_top__DOT__im2col_done));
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
