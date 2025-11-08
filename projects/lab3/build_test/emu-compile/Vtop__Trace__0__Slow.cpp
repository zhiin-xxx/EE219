// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Tracing implementation internals
#include "verilated_vcd_c.h"
#include "Vtop__Syms.h"


VL_ATTR_COLD void Vtop___024root__trace_init_sub__TOP__0(Vtop___024root* vlSelf, VerilatedVcd* tracep) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_init_sub__TOP__0\n"); );
    // Init
    const int c = vlSymsp->__Vm_baseCode;
    // Body
    tracep->declBit(c+652,"clk", false,-1);
    tracep->pushNamePrefix("pe_top ");
    tracep->declBit(c+652,"clk", false,-1);
    tracep->declBus(c+655,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+656,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+657,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+658,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+658,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+658,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+658,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+659,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+660,"M", false,-1, 31,0);
    tracep->declBus(c+661,"N", false,-1, 31,0);
    tracep->declBus(c+658,"K", false,-1, 31,0);
    tracep->declBus(c+662,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+662,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+663,"MEM_SIZE", false,-1, 31,0);
    tracep->declBus(c+664,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+665,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+666,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+667,"OUTPUT_BASE", false,-1, 31,0);
    tracep->declArray(c+1,"X", false,-1, 767,0);
    tracep->declArray(c+25,"W", false,-1, 255,0);
    tracep->declArray(c+668,"Y", false,-1, 255,0);
    tracep->declBit(c+676,"mem_w_en", false,-1);
    tracep->declBus(c+677,"mem_addr", false,-1, 31,0);
    for (int i = 0; i < 18; ++i) {
        tracep->declArray(c+34+i*24,"X_buffer", true,(i+0), 767,0);
    }
    for (int i = 0; i < 18; ++i) {
        tracep->declArray(c+466+i*8,"W_buffer", true,(i+0), 255,0);
    }
    tracep->declBus(c+653,"addr_rd", false,-1, 31,0);
    tracep->declBus(c+610,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+644,"data_rd", false,-1, 31,0);
    tracep->declBus(c+611,"data_wr", false,-1, 31,0);
    tracep->declBit(c+612,"mem_wr_en", false,-1);
    tracep->declBit(c+645,"rst_im2col", false,-1);
    tracep->declBit(c+646,"rst_systolic", false,-1);
    tracep->declBit(c+654,"im2col_done", false,-1);
    tracep->declBit(c+678,"systolic_done", false,-1);
    tracep->declBus(c+647,"state", false,-1, 1,0);
    tracep->declBit(c+648,"rst_n", false,-1);
    tracep->declBus(c+649,"rst_cnt", false,-1, 1,0);
    tracep->declBus(c+679,"pi", false,-1, 31,0);
    tracep->declBus(c+650,"ph", false,-1, 31,0);
    tracep->declBus(c+680,"pw", false,-1, 31,0);
    tracep->declBus(c+651,"pc", false,-1, 31,0);
    tracep->declBus(c+33,"X_count", false,-1, 31,0);
    tracep->declBus(c+681,"a", false,-1, 31,0);
    tracep->pushNamePrefix("im2col ");
    tracep->declBus(c+658,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+658,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+658,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+662,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+662,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+659,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+658,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+664,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+666,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+665,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+682,"N", false,-1, 31,0);
    tracep->declBit(c+652,"clk", false,-1);
    tracep->declBit(c+645,"rst_n", false,-1);
    tracep->declBus(c+644,"data_rd", false,-1, 31,0);
    tracep->declBus(c+611,"data_wr", false,-1, 31,0);
    tracep->declBus(c+610,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+653,"addr_rd", false,-1, 31,0);
    tracep->declBit(c+654,"done", false,-1);
    tracep->declBit(c+612,"mem_wr_en", false,-1);
    tracep->pushNamePrefix("feature_map");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+613,"[0]", false,-1, 31,0);
    tracep->declBus(c+614,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->declBus(c+615,"[0]", false,-1, 31,0);
    tracep->declBus(c+616,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+617,"[0]", false,-1, 31,0);
    tracep->declBus(c+618,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->declBus(c+619,"[0]", false,-1, 31,0);
    tracep->declBus(c+620,"[1]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->declBus(c+682,"N_WIDTH", false,-1, 31,0);
    tracep->declBus(c+682,"H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+682,"W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+682,"C_WIDTH", false,-1, 31,0);
    tracep->declBus(c+682,"OUT_H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+682,"OUT_W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+658,"FILTER_WIDTH", false,-1, 31,0);
    tracep->declBus(c+682,"FILTER_NUM_WIDTH", false,-1, 31,0);
    tracep->declBus(c+683,"IMG_H_M1", false,-1, 0,0);
    tracep->declBus(c+683,"IMG_W_M1", false,-1, 0,0);
    tracep->declBus(c+683,"OUT_H_M1", false,-1, 0,0);
    tracep->declBus(c+683,"OUT_W_M1", false,-1, 0,0);
    tracep->declBus(c+683,"IMG_C_M1", false,-1, 0,0);
    tracep->declBus(c+683,"FILTER_NUM_M1", false,-1, 0,0);
    tracep->declBus(c+621,"n_cnt", false,-1, 0,0);
    tracep->declBus(c+622,"h_cnt", false,-1, 0,0);
    tracep->declBus(c+623,"w_cnt", false,-1, 0,0);
    tracep->declBus(c+624,"c_cnt", false,-1, 0,0);
    tracep->declBus(c+625,"n_s", false,-1, 0,0);
    tracep->declBus(c+626,"oh_cnt", false,-1, 0,0);
    tracep->declBus(c+627,"ow_cnt", false,-1, 0,0);
    tracep->declBus(c+628,"fh_cnt", false,-1, 1,0);
    tracep->declBus(c+629,"fw_cnt", false,-1, 1,0);
    tracep->declBus(c+630,"ch_cnt", false,-1, 0,0);
    tracep->declBus(c+631,"fh_w_cnt", false,-1, 1,0);
    tracep->declBus(c+632,"fw_w_cnt", false,-1, 1,0);
    tracep->declBus(c+633,"ch_w_cnt", false,-1, 0,0);
    tracep->declBus(c+634,"fn_w", false,-1, 0,0);
    tracep->declBus(c+635,"fn_s", false,-1, 0,0);
    tracep->declBus(c+636,"fh_s_cnt", false,-1, 1,0);
    tracep->declBus(c+637,"fw_s_cnt", false,-1, 1,0);
    tracep->declBus(c+638,"ch_s_cnt", false,-1, 0,0);
    tracep->declBus(c+653,"addr_rd_reg", false,-1, 31,0);
    tracep->declBus(c+610,"addr_wr_reg", false,-1, 31,0);
    tracep->declBus(c+611,"data_wr_reg", false,-1, 31,0);
    tracep->declBus(c+682,"PADDING", false,-1, 31,0);
    tracep->declBus(c+682,"STRIDE", false,-1, 31,0);
    tracep->declBus(c+658,"OUT_H", false,-1, 31,0);
    tracep->declBus(c+658,"OUT_W", false,-1, 31,0);
    tracep->declBus(c+639,"state", false,-1, 2,0);
    tracep->declBus(c+684,"IDLE", false,-1, 2,0);
    tracep->declBus(c+685,"INPUT_READ", false,-1, 2,0);
    tracep->declBus(c+686,"INPUT_STORE", false,-1, 2,0);
    tracep->declBus(c+687,"WEIGHT_READ", false,-1, 2,0);
    tracep->declBus(c+688,"WEIGHT_STORE", false,-1, 2,0);
    tracep->declBus(c+689,"QUIT", false,-1, 2,0);
    tracep->declBus(c+690,"INPUT_LATENCY", false,-1, 2,0);
    tracep->declBus(c+691,"INPUT_LATENCY_WEIGHT", false,-1, 2,0);
    tracep->declBus(c+692,"pi", false,-1, 31,0);
    tracep->declBus(c+693,"ph", false,-1, 31,0);
    tracep->declBus(c+694,"pw", false,-1, 31,0);
    tracep->declBus(c+695,"pc", false,-1, 31,0);
    tracep->declBus(c+640,"write_phase", false,-1, 1,0);
    tracep->declBus(c+696,"WP_PREP", false,-1, 1,0);
    tracep->declBus(c+697,"WP_FIRE", false,-1, 1,0);
    tracep->declBus(c+698,"WP_POST", false,-1, 1,0);
    tracep->pushNamePrefix("unnamedblk1 ");
    tracep->declBus(c+641,"src_h", false,-1, 31,0);
    tracep->declBus(c+642,"src_w", false,-1, 31,0);
    tracep->declBus(c+643,"val", false,-1, 31,0);
    tracep->popNamePrefix(2);
    tracep->pushNamePrefix("systolic_array ");
    tracep->declBus(c+655,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+656,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+657,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+662,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBit(c+652,"clk", false,-1);
    tracep->declBit(c+646,"rst_n", false,-1);
    tracep->declBus(c+699,"M", false,-1, 31,0);
    tracep->declBus(c+700,"N", false,-1, 31,0);
    tracep->declBus(c+658,"K", false,-1, 31,0);
    tracep->declArray(c+1,"X", false,-1, 767,0);
    tracep->declArray(c+25,"W", false,-1, 255,0);
    tracep->declArray(c+668,"Y", false,-1, 255,0);
    tracep->declBit(c+676,"mem_w_en", false,-1);
    tracep->declBus(c+677,"mem_addr", false,-1, 31,0);
    tracep->declBit(c+678,"done", false,-1);
    tracep->popNamePrefix(2);
}

VL_ATTR_COLD void Vtop___024root__trace_init_top(Vtop___024root* vlSelf, VerilatedVcd* tracep) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_init_top\n"); );
    // Body
    Vtop___024root__trace_init_sub__TOP__0(vlSelf, tracep);
}

VL_ATTR_COLD void Vtop___024root__trace_full_top_0(void* voidSelf, VerilatedVcd::Buffer* bufp);
void Vtop___024root__trace_chg_top_0(void* voidSelf, VerilatedVcd::Buffer* bufp);
void Vtop___024root__trace_cleanup(void* voidSelf, VerilatedVcd* /*unused*/);

VL_ATTR_COLD void Vtop___024root__trace_register(Vtop___024root* vlSelf, VerilatedVcd* tracep) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_register\n"); );
    // Body
    tracep->addFullCb(&Vtop___024root__trace_full_top_0, vlSelf);
    tracep->addChgCb(&Vtop___024root__trace_chg_top_0, vlSelf);
    tracep->addCleanupCb(&Vtop___024root__trace_cleanup, vlSelf);
}

VL_ATTR_COLD void Vtop___024root__trace_full_sub_0(Vtop___024root* vlSelf, VerilatedVcd::Buffer* bufp);

VL_ATTR_COLD void Vtop___024root__trace_full_top_0(void* voidSelf, VerilatedVcd::Buffer* bufp) {
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_full_top_0\n"); );
    // Init
    Vtop___024root* const __restrict vlSelf VL_ATTR_UNUSED = static_cast<Vtop___024root*>(voidSelf);
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    // Body
    Vtop___024root__trace_full_sub_0((&vlSymsp->TOP), bufp);
}

VL_ATTR_COLD void Vtop___024root__trace_full_sub_0(Vtop___024root* vlSelf, VerilatedVcd::Buffer* bufp) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root__trace_full_sub_0\n"); );
    // Init
    uint32_t* const oldp VL_ATTR_UNUSED = bufp->oldp(vlSymsp->__Vm_baseCode);
    // Body
    bufp->fullWData(oldp+1,(vlSelf->pe_top__DOT__X),768);
    bufp->fullWData(oldp+25,(vlSelf->pe_top__DOT__W),256);
    bufp->fullIData(oldp+33,(vlSelf->pe_top__DOT__X_count),32);
    bufp->fullWData(oldp+34,(vlSelf->pe_top__DOT__X_buffer[0]),768);
    bufp->fullWData(oldp+58,(vlSelf->pe_top__DOT__X_buffer[1]),768);
    bufp->fullWData(oldp+82,(vlSelf->pe_top__DOT__X_buffer[2]),768);
    bufp->fullWData(oldp+106,(vlSelf->pe_top__DOT__X_buffer[3]),768);
    bufp->fullWData(oldp+130,(vlSelf->pe_top__DOT__X_buffer[4]),768);
    bufp->fullWData(oldp+154,(vlSelf->pe_top__DOT__X_buffer[5]),768);
    bufp->fullWData(oldp+178,(vlSelf->pe_top__DOT__X_buffer[6]),768);
    bufp->fullWData(oldp+202,(vlSelf->pe_top__DOT__X_buffer[7]),768);
    bufp->fullWData(oldp+226,(vlSelf->pe_top__DOT__X_buffer[8]),768);
    bufp->fullWData(oldp+250,(vlSelf->pe_top__DOT__X_buffer[9]),768);
    bufp->fullWData(oldp+274,(vlSelf->pe_top__DOT__X_buffer[10]),768);
    bufp->fullWData(oldp+298,(vlSelf->pe_top__DOT__X_buffer[11]),768);
    bufp->fullWData(oldp+322,(vlSelf->pe_top__DOT__X_buffer[12]),768);
    bufp->fullWData(oldp+346,(vlSelf->pe_top__DOT__X_buffer[13]),768);
    bufp->fullWData(oldp+370,(vlSelf->pe_top__DOT__X_buffer[14]),768);
    bufp->fullWData(oldp+394,(vlSelf->pe_top__DOT__X_buffer[15]),768);
    bufp->fullWData(oldp+418,(vlSelf->pe_top__DOT__X_buffer[16]),768);
    bufp->fullWData(oldp+442,(vlSelf->pe_top__DOT__X_buffer[17]),768);
    bufp->fullWData(oldp+466,(vlSelf->pe_top__DOT__W_buffer[0]),256);
    bufp->fullWData(oldp+474,(vlSelf->pe_top__DOT__W_buffer[1]),256);
    bufp->fullWData(oldp+482,(vlSelf->pe_top__DOT__W_buffer[2]),256);
    bufp->fullWData(oldp+490,(vlSelf->pe_top__DOT__W_buffer[3]),256);
    bufp->fullWData(oldp+498,(vlSelf->pe_top__DOT__W_buffer[4]),256);
    bufp->fullWData(oldp+506,(vlSelf->pe_top__DOT__W_buffer[5]),256);
    bufp->fullWData(oldp+514,(vlSelf->pe_top__DOT__W_buffer[6]),256);
    bufp->fullWData(oldp+522,(vlSelf->pe_top__DOT__W_buffer[7]),256);
    bufp->fullWData(oldp+530,(vlSelf->pe_top__DOT__W_buffer[8]),256);
    bufp->fullWData(oldp+538,(vlSelf->pe_top__DOT__W_buffer[9]),256);
    bufp->fullWData(oldp+546,(vlSelf->pe_top__DOT__W_buffer[10]),256);
    bufp->fullWData(oldp+554,(vlSelf->pe_top__DOT__W_buffer[11]),256);
    bufp->fullWData(oldp+562,(vlSelf->pe_top__DOT__W_buffer[12]),256);
    bufp->fullWData(oldp+570,(vlSelf->pe_top__DOT__W_buffer[13]),256);
    bufp->fullWData(oldp+578,(vlSelf->pe_top__DOT__W_buffer[14]),256);
    bufp->fullWData(oldp+586,(vlSelf->pe_top__DOT__W_buffer[15]),256);
    bufp->fullWData(oldp+594,(vlSelf->pe_top__DOT__W_buffer[16]),256);
    bufp->fullWData(oldp+602,(vlSelf->pe_top__DOT__W_buffer[17]),256);
    bufp->fullIData(oldp+610,(vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg),32);
    bufp->fullIData(oldp+611,(vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg),32);
    bufp->fullBit(oldp+612,(vlSelf->pe_top__DOT__mem_wr_en));
    bufp->fullIData(oldp+613,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                              [0U][0U][0U][0U]),32);
    bufp->fullIData(oldp+614,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                              [0U][0U][0U][1U]),32);
    bufp->fullIData(oldp+615,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                              [0U][0U][1U][0U]),32);
    bufp->fullIData(oldp+616,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                              [0U][0U][1U][1U]),32);
    bufp->fullIData(oldp+617,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                              [0U][1U][0U][0U]),32);
    bufp->fullIData(oldp+618,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                              [0U][1U][0U][1U]),32);
    bufp->fullIData(oldp+619,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                              [0U][1U][1U][0U]),32);
    bufp->fullIData(oldp+620,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                              [0U][1U][1U][1U]),32);
    bufp->fullBit(oldp+621,(vlSelf->pe_top__DOT__im2col__DOT__n_cnt));
    bufp->fullBit(oldp+622,(vlSelf->pe_top__DOT__im2col__DOT__h_cnt));
    bufp->fullBit(oldp+623,(vlSelf->pe_top__DOT__im2col__DOT__w_cnt));
    bufp->fullBit(oldp+624,(vlSelf->pe_top__DOT__im2col__DOT__c_cnt));
    bufp->fullBit(oldp+625,(vlSelf->pe_top__DOT__im2col__DOT__n_s));
    bufp->fullBit(oldp+626,(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt));
    bufp->fullBit(oldp+627,(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt));
    bufp->fullCData(oldp+628,(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt),2);
    bufp->fullCData(oldp+629,(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt),2);
    bufp->fullBit(oldp+630,(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt));
    bufp->fullCData(oldp+631,(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt),2);
    bufp->fullCData(oldp+632,(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt),2);
    bufp->fullBit(oldp+633,(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt));
    bufp->fullBit(oldp+634,(vlSelf->pe_top__DOT__im2col__DOT__fn_w));
    bufp->fullBit(oldp+635,(vlSelf->pe_top__DOT__im2col__DOT__fn_s));
    bufp->fullCData(oldp+636,(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt),2);
    bufp->fullCData(oldp+637,(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt),2);
    bufp->fullBit(oldp+638,(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt));
    bufp->fullCData(oldp+639,(vlSelf->pe_top__DOT__im2col__DOT__state),3);
    bufp->fullCData(oldp+640,(vlSelf->pe_top__DOT__im2col__DOT__write_phase),2);
    bufp->fullIData(oldp+641,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h),32);
    bufp->fullIData(oldp+642,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w),32);
    bufp->fullIData(oldp+643,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val),32);
    bufp->fullIData(oldp+644,(vlSelf->pe_top__DOT__data_rd),32);
    bufp->fullBit(oldp+645,(vlSelf->pe_top__DOT__rst_im2col));
    bufp->fullBit(oldp+646,(vlSelf->pe_top__DOT__rst_systolic));
    bufp->fullCData(oldp+647,(vlSelf->pe_top__DOT__state),2);
    bufp->fullBit(oldp+648,(vlSelf->pe_top__DOT__rst_n));
    bufp->fullCData(oldp+649,(vlSelf->pe_top__DOT__rst_cnt),2);
    bufp->fullIData(oldp+650,(vlSelf->pe_top__DOT__ph),32);
    bufp->fullIData(oldp+651,(vlSelf->pe_top__DOT__pc),32);
    bufp->fullBit(oldp+652,(vlSelf->clk));
    bufp->fullIData(oldp+653,(vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg),32);
    bufp->fullBit(oldp+654,(vlSelf->pe_top__DOT__im2col_done));
    bufp->fullIData(oldp+655,(0x18U),32);
    bufp->fullIData(oldp+656,(0x48U),32);
    bufp->fullIData(oldp+657,(8U),32);
    bufp->fullIData(oldp+658,(2U),32);
    bufp->fullIData(oldp+659,(3U),32);
    bufp->fullIData(oldp+660,(4U),32);
    bufp->fullIData(oldp+661,(0x12U),32);
    bufp->fullIData(oldp+662,(0x20U),32);
    bufp->fullIData(oldp+663,(0x5000U),32);
    bufp->fullIData(oldp+664,(0U),32);
    bufp->fullIData(oldp+665,(0x1000U),32);
    bufp->fullIData(oldp+666,(0x2000U),32);
    bufp->fullIData(oldp+667,(0x3000U),32);
    bufp->fullWData(oldp+668,(vlSelf->pe_top__DOT__Y),256);
    bufp->fullBit(oldp+676,(vlSelf->pe_top__DOT__mem_w_en));
    bufp->fullIData(oldp+677,(vlSelf->pe_top__DOT__mem_addr),32);
    bufp->fullBit(oldp+678,(vlSelf->pe_top__DOT__systolic_done));
    bufp->fullIData(oldp+679,(vlSelf->pe_top__DOT__pi),32);
    bufp->fullIData(oldp+680,(vlSelf->pe_top__DOT__pw),32);
    bufp->fullIData(oldp+681,(vlSelf->pe_top__DOT__a),32);
    bufp->fullIData(oldp+682,(1U),32);
    bufp->fullBit(oldp+683,(1U));
    bufp->fullCData(oldp+684,(0U),3);
    bufp->fullCData(oldp+685,(1U),3);
    bufp->fullCData(oldp+686,(2U),3);
    bufp->fullCData(oldp+687,(3U),3);
    bufp->fullCData(oldp+688,(4U),3);
    bufp->fullCData(oldp+689,(5U),3);
    bufp->fullCData(oldp+690,(6U),3);
    bufp->fullCData(oldp+691,(7U),3);
    bufp->fullIData(oldp+692,(vlSelf->pe_top__DOT__im2col__DOT__pi),32);
    bufp->fullIData(oldp+693,(vlSelf->pe_top__DOT__im2col__DOT__ph),32);
    bufp->fullIData(oldp+694,(vlSelf->pe_top__DOT__im2col__DOT__pw),32);
    bufp->fullIData(oldp+695,(vlSelf->pe_top__DOT__im2col__DOT__pc),32);
    bufp->fullCData(oldp+696,(1U),2);
    bufp->fullCData(oldp+697,(2U),2);
    bufp->fullCData(oldp+698,(3U),2);
    bufp->fullIData(oldp+699,(4U),32);
    bufp->fullIData(oldp+700,(0x12U),32);
}
