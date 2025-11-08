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
        bufp->chgWData(oldp+33,(vlSelf->pe_top__DOT__X_buffer[0]),768);
        bufp->chgWData(oldp+57,(vlSelf->pe_top__DOT__X_buffer[1]),768);
        bufp->chgWData(oldp+81,(vlSelf->pe_top__DOT__X_buffer[2]),768);
        bufp->chgWData(oldp+105,(vlSelf->pe_top__DOT__X_buffer[3]),768);
        bufp->chgWData(oldp+129,(vlSelf->pe_top__DOT__X_buffer[4]),768);
        bufp->chgWData(oldp+153,(vlSelf->pe_top__DOT__X_buffer[5]),768);
        bufp->chgWData(oldp+177,(vlSelf->pe_top__DOT__X_buffer[6]),768);
        bufp->chgWData(oldp+201,(vlSelf->pe_top__DOT__X_buffer[7]),768);
        bufp->chgWData(oldp+225,(vlSelf->pe_top__DOT__X_buffer[8]),768);
        bufp->chgWData(oldp+249,(vlSelf->pe_top__DOT__X_buffer[9]),768);
        bufp->chgWData(oldp+273,(vlSelf->pe_top__DOT__X_buffer[10]),768);
        bufp->chgWData(oldp+297,(vlSelf->pe_top__DOT__X_buffer[11]),768);
        bufp->chgWData(oldp+321,(vlSelf->pe_top__DOT__X_buffer[12]),768);
        bufp->chgWData(oldp+345,(vlSelf->pe_top__DOT__X_buffer[13]),768);
        bufp->chgWData(oldp+369,(vlSelf->pe_top__DOT__X_buffer[14]),768);
        bufp->chgWData(oldp+393,(vlSelf->pe_top__DOT__X_buffer[15]),768);
        bufp->chgWData(oldp+417,(vlSelf->pe_top__DOT__X_buffer[16]),768);
        bufp->chgWData(oldp+441,(vlSelf->pe_top__DOT__X_buffer[17]),768);
        bufp->chgWData(oldp+465,(vlSelf->pe_top__DOT__W_buffer[0]),256);
        bufp->chgWData(oldp+473,(vlSelf->pe_top__DOT__W_buffer[1]),256);
        bufp->chgWData(oldp+481,(vlSelf->pe_top__DOT__W_buffer[2]),256);
        bufp->chgWData(oldp+489,(vlSelf->pe_top__DOT__W_buffer[3]),256);
        bufp->chgWData(oldp+497,(vlSelf->pe_top__DOT__W_buffer[4]),256);
        bufp->chgWData(oldp+505,(vlSelf->pe_top__DOT__W_buffer[5]),256);
        bufp->chgWData(oldp+513,(vlSelf->pe_top__DOT__W_buffer[6]),256);
        bufp->chgWData(oldp+521,(vlSelf->pe_top__DOT__W_buffer[7]),256);
        bufp->chgWData(oldp+529,(vlSelf->pe_top__DOT__W_buffer[8]),256);
        bufp->chgWData(oldp+537,(vlSelf->pe_top__DOT__W_buffer[9]),256);
        bufp->chgWData(oldp+545,(vlSelf->pe_top__DOT__W_buffer[10]),256);
        bufp->chgWData(oldp+553,(vlSelf->pe_top__DOT__W_buffer[11]),256);
        bufp->chgWData(oldp+561,(vlSelf->pe_top__DOT__W_buffer[12]),256);
        bufp->chgWData(oldp+569,(vlSelf->pe_top__DOT__W_buffer[13]),256);
        bufp->chgWData(oldp+577,(vlSelf->pe_top__DOT__W_buffer[14]),256);
        bufp->chgWData(oldp+585,(vlSelf->pe_top__DOT__W_buffer[15]),256);
        bufp->chgWData(oldp+593,(vlSelf->pe_top__DOT__W_buffer[16]),256);
        bufp->chgWData(oldp+601,(vlSelf->pe_top__DOT__W_buffer[17]),256);
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[3U])) {
        bufp->chgIData(oldp+609,(vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg),32);
        bufp->chgIData(oldp+610,(vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg),32);
        bufp->chgBit(oldp+611,(vlSelf->pe_top__DOT__mem_wr_en));
        bufp->chgIData(oldp+612,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                 [0U][0U][0U][0U]),32);
        bufp->chgIData(oldp+613,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                 [0U][0U][0U][1U]),32);
        bufp->chgIData(oldp+614,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                 [0U][0U][1U][0U]),32);
        bufp->chgIData(oldp+615,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                 [0U][0U][1U][1U]),32);
        bufp->chgIData(oldp+616,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                 [0U][1U][0U][0U]),32);
        bufp->chgIData(oldp+617,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                 [0U][1U][0U][1U]),32);
        bufp->chgIData(oldp+618,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                 [0U][1U][1U][0U]),32);
        bufp->chgIData(oldp+619,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                                 [0U][1U][1U][1U]),32);
        bufp->chgBit(oldp+620,(vlSelf->pe_top__DOT__im2col__DOT__n_cnt));
        bufp->chgBit(oldp+621,(vlSelf->pe_top__DOT__im2col__DOT__h_cnt));
        bufp->chgBit(oldp+622,(vlSelf->pe_top__DOT__im2col__DOT__w_cnt));
        bufp->chgBit(oldp+623,(vlSelf->pe_top__DOT__im2col__DOT__c_cnt));
        bufp->chgBit(oldp+624,(vlSelf->pe_top__DOT__im2col__DOT__n_s));
        bufp->chgBit(oldp+625,(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt));
        bufp->chgBit(oldp+626,(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt));
        bufp->chgCData(oldp+627,(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),2);
        bufp->chgCData(oldp+628,(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt),2);
        bufp->chgBit(oldp+629,(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt));
        bufp->chgCData(oldp+630,(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt),2);
        bufp->chgCData(oldp+631,(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt),2);
        bufp->chgBit(oldp+632,(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt));
        bufp->chgBit(oldp+633,(vlSelf->pe_top__DOT__im2col__DOT__fn_w));
        bufp->chgBit(oldp+634,(vlSelf->pe_top__DOT__im2col__DOT__fn_s));
        bufp->chgCData(oldp+635,(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt),2);
        bufp->chgCData(oldp+636,(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt),2);
        bufp->chgBit(oldp+637,(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt));
        bufp->chgCData(oldp+638,(vlSelf->pe_top__DOT__im2col__DOT__state),3);
        bufp->chgCData(oldp+639,(vlSelf->pe_top__DOT__im2col__DOT__write_phase),2);
        bufp->chgIData(oldp+640,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h),32);
        bufp->chgIData(oldp+641,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w),32);
        bufp->chgIData(oldp+642,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val),32);
    }
    if (VL_UNLIKELY(vlSelf->__Vm_traceActivity[4U])) {
        bufp->chgIData(oldp+643,(vlSelf->pe_top__DOT__data_rd),32);
        bufp->chgBit(oldp+644,(vlSelf->pe_top__DOT__rst_im2col));
        bufp->chgBit(oldp+645,(vlSelf->pe_top__DOT__rst_systolic));
        bufp->chgCData(oldp+646,(vlSelf->pe_top__DOT__state),2);
        bufp->chgBit(oldp+647,(vlSelf->pe_top__DOT__rst_n));
        bufp->chgCData(oldp+648,(vlSelf->pe_top__DOT__rst_cnt),2);
        bufp->chgIData(oldp+649,(vlSelf->pe_top__DOT__ph),32);
        bufp->chgIData(oldp+650,(vlSelf->pe_top__DOT__pc),32);
    }
    bufp->chgBit(oldp+651,(vlSelf->clk));
    bufp->chgIData(oldp+652,(vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg),32);
    bufp->chgBit(oldp+653,(vlSelf->pe_top__DOT__im2col_done));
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
