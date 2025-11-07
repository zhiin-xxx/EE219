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
    tracep->declBit(c+216,"clk", false,-1);
    tracep->pushNamePrefix("pe_top ");
    tracep->declBit(c+216,"clk", false,-1);
    tracep->declBus(c+220,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+221,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+222,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+223,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+224,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+225,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+226,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+225,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+224,"M", false,-1, 31,0);
    tracep->declBus(c+223,"N", false,-1, 31,0);
    tracep->declBus(c+226,"K", false,-1, 31,0);
    tracep->declBus(c+227,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+227,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+228,"MEM_SIZE", false,-1, 31,0);
    tracep->declBus(c+229,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+230,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+231,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+232,"OUTPUT_BASE", false,-1, 31,0);
    tracep->declArray(c+47,"X", false,-1, 767,0);
    tracep->declArray(c+71,"W", false,-1, 255,0);
    tracep->declArray(c+233,"Y", false,-1, 255,0);
    tracep->declBit(c+241,"mem_w_en", false,-1);
    tracep->declBus(c+242,"mem_addr", false,-1, 31,0);
    for (int i = 0; i < 4; ++i) {
        tracep->declArray(c+88+i*24,"X_buffer", true,(i+0), 767,0);
    }
    for (int i = 0; i < 4; ++i) {
        tracep->declArray(c+184+i*8,"W_buffer", true,(i+0), 255,0);
    }
    tracep->declBus(c+217,"addr_rd", false,-1, 31,0);
    tracep->declBus(c+1,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+80,"data_rd", false,-1, 31,0);
    tracep->declBus(c+2,"data_wr", false,-1, 31,0);
    tracep->declBit(c+3,"mem_wr_en", false,-1);
    tracep->declBit(c+81,"rst_im2col", false,-1);
    tracep->declBit(c+82,"rst_systolic", false,-1);
    tracep->declBit(c+218,"im2col_done", false,-1);
    tracep->declBit(c+243,"systolic_done", false,-1);
    tracep->declBus(c+83,"state", false,-1, 1,0);
    tracep->declBit(c+84,"rst_n", false,-1);
    tracep->declBus(c+85,"rst_cnt", false,-1, 1,0);
    tracep->declBus(c+244,"pi", false,-1, 31,0);
    tracep->declBus(c+86,"ph", false,-1, 31,0);
    tracep->declBus(c+245,"pw", false,-1, 31,0);
    tracep->declBus(c+87,"pc", false,-1, 31,0);
    tracep->declBus(c+79,"X_count", false,-1, 31,0);
    tracep->pushNamePrefix("im2col ");
    tracep->declBus(c+223,"IMG_C", false,-1, 31,0);
    tracep->declBus(c+225,"IMG_W", false,-1, 31,0);
    tracep->declBus(c+224,"IMG_H", false,-1, 31,0);
    tracep->declBus(c+227,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBus(c+227,"ADDR_WIDTH", false,-1, 31,0);
    tracep->declBus(c+225,"FILTER_SIZE", false,-1, 31,0);
    tracep->declBus(c+226,"FILTER_NUM", false,-1, 31,0);
    tracep->declBus(c+229,"IMG_BASE", false,-1, 31,0);
    tracep->declBus(c+231,"IM2COL_BASE", false,-1, 31,0);
    tracep->declBus(c+230,"WEIGHT_BASE", false,-1, 31,0);
    tracep->declBus(c+225,"N", false,-1, 31,0);
    tracep->declBit(c+216,"clk", false,-1);
    tracep->declBit(c+81,"rst_n", false,-1);
    tracep->declBus(c+80,"data_rd", false,-1, 31,0);
    tracep->declBus(c+2,"data_wr", false,-1, 31,0);
    tracep->declBus(c+1,"addr_wr", false,-1, 31,0);
    tracep->declBus(c+217,"addr_rd", false,-1, 31,0);
    tracep->declBit(c+218,"done", false,-1);
    tracep->declBit(c+3,"mem_wr_en", false,-1);
    tracep->pushNamePrefix("feature_map");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+4,"[0]", false,-1, 31,0);
    tracep->declBus(c+5,"[1]", false,-1, 31,0);
    tracep->declBus(c+6,"[2]", false,-1, 31,0);
    tracep->declBus(c+7,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+8,"[0]", false,-1, 31,0);
    tracep->declBus(c+9,"[1]", false,-1, 31,0);
    tracep->declBus(c+10,"[2]", false,-1, 31,0);
    tracep->declBus(c+11,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[2]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+12,"[0]", false,-1, 31,0);
    tracep->declBus(c+13,"[1]", false,-1, 31,0);
    tracep->declBus(c+14,"[2]", false,-1, 31,0);
    tracep->declBus(c+15,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->declBus(c+225,"N_WIDTH", false,-1, 31,0);
    tracep->declBus(c+226,"H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+225,"W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+226,"C_WIDTH", false,-1, 31,0);
    tracep->declBus(c+226,"OUT_H_WIDTH", false,-1, 31,0);
    tracep->declBus(c+225,"OUT_W_WIDTH", false,-1, 31,0);
    tracep->declBus(c+225,"FILTER_WIDTH", false,-1, 31,0);
    tracep->declBus(c+225,"FILTER_NUM_WIDTH", false,-1, 31,0);
    tracep->declBus(c+224,"IMG_C_M1", false,-1, 31,0);
    tracep->declBus(c+225,"FILTER_NUM_M1", false,-1, 31,0);
    tracep->declBus(c+246,"FILTER_SIZE_M1", false,-1, 31,0);
    tracep->declBus(c+16,"n_cnt", false,-1, 0,0);
    tracep->declBus(c+17,"h_cnt", false,-1, 1,0);
    tracep->declBus(c+18,"w_cnt", false,-1, 0,0);
    tracep->declBus(c+19,"c_cnt", false,-1, 1,0);
    tracep->declBus(c+20,"n_s", false,-1, 0,0);
    tracep->declBus(c+21,"oh_cnt", false,-1, 1,0);
    tracep->declBus(c+22,"ow_cnt", false,-1, 0,0);
    tracep->declBus(c+23,"fh_cnt", false,-1, 0,0);
    tracep->declBus(c+24,"fw_cnt", false,-1, 0,0);
    tracep->declBus(c+25,"ch_cnt", false,-1, 1,0);
    tracep->declBus(c+26,"fh_w_cnt", false,-1, 0,0);
    tracep->declBus(c+27,"fw_w_cnt", false,-1, 0,0);
    tracep->declBus(c+28,"ch_w_cnt", false,-1, 1,0);
    tracep->declBus(c+29,"fn_w", false,-1, 0,0);
    tracep->declBus(c+30,"fn_s", false,-1, 0,0);
    tracep->declBus(c+31,"fh_s_cnt", false,-1, 0,0);
    tracep->declBus(c+32,"fw_s_cnt", false,-1, 0,0);
    tracep->declBus(c+33,"ch_s_cnt", false,-1, 1,0);
    tracep->pushNamePrefix("weight_map");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+34,"[0]", false,-1, 31,0);
    tracep->declBus(c+35,"[1]", false,-1, 31,0);
    tracep->declBus(c+36,"[2]", false,-1, 31,0);
    tracep->declBus(c+37,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->pushNamePrefix("[1]");
    tracep->pushNamePrefix("[0]");
    tracep->pushNamePrefix("[0]");
    tracep->declBus(c+38,"[0]", false,-1, 31,0);
    tracep->declBus(c+39,"[1]", false,-1, 31,0);
    tracep->declBus(c+40,"[2]", false,-1, 31,0);
    tracep->declBus(c+41,"[3]", false,-1, 31,0);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->popNamePrefix(1);
    tracep->declBus(c+217,"addr_rd_reg", false,-1, 31,0);
    tracep->declBus(c+1,"addr_wr_reg", false,-1, 31,0);
    tracep->declBus(c+2,"data_wr_reg", false,-1, 31,0);
    tracep->declBus(c+246,"PADDING", false,-1, 31,0);
    tracep->declBus(c+225,"STRIDE", false,-1, 31,0);
    tracep->declBus(c+224,"OUT_H", false,-1, 31,0);
    tracep->declBus(c+225,"OUT_W", false,-1, 31,0);
    tracep->declBus(c+42,"state", false,-1, 2,0);
    tracep->declBus(c+247,"IDLE", false,-1, 2,0);
    tracep->declBus(c+248,"INPUT_READ", false,-1, 2,0);
    tracep->declBus(c+249,"INPUT_STORE", false,-1, 2,0);
    tracep->declBus(c+250,"WEIGHT_READ", false,-1, 2,0);
    tracep->declBus(c+251,"WEIGHT_STORE", false,-1, 2,0);
    tracep->declBus(c+252,"QUIT", false,-1, 2,0);
    tracep->declBus(c+253,"INPUT_LATENCY", false,-1, 2,0);
    tracep->declBus(c+254,"INPUT_LATENCY_WEIGHT", false,-1, 2,0);
    tracep->declBus(c+255,"pi", false,-1, 31,0);
    tracep->declBus(c+256,"ph", false,-1, 31,0);
    tracep->declBus(c+257,"pw", false,-1, 31,0);
    tracep->declBus(c+258,"pc", false,-1, 31,0);
    tracep->declBus(c+43,"write_phase", false,-1, 1,0);
    tracep->declBus(c+259,"WP_PREP", false,-1, 1,0);
    tracep->declBus(c+260,"WP_FIRE", false,-1, 1,0);
    tracep->declBus(c+261,"WP_POST", false,-1, 1,0);
    tracep->pushNamePrefix("unnamedblk1 ");
    tracep->declBus(c+44,"src_h", false,-1, 31,0);
    tracep->declBus(c+45,"src_w", false,-1, 31,0);
    tracep->declBus(c+46,"val", false,-1, 31,0);
    tracep->popNamePrefix(2);
    tracep->pushNamePrefix("systolic_array ");
    tracep->declBus(c+220,"ARRAY_SIZE_M_MAX", false,-1, 31,0);
    tracep->declBus(c+221,"ARRAY_SIZE_N_MAX", false,-1, 31,0);
    tracep->declBus(c+222,"ARRAY_SIZE_K_MAX", false,-1, 31,0);
    tracep->declBus(c+227,"DATA_WIDTH", false,-1, 31,0);
    tracep->declBit(c+216,"clk", false,-1);
    tracep->declBit(c+82,"rst_n", false,-1);
    tracep->declBus(c+262,"M", false,-1, 31,0);
    tracep->declBus(c+263,"N", false,-1, 31,0);
    tracep->declBus(c+226,"K", false,-1, 31,0);
    tracep->declArray(c+47,"X", false,-1, 767,0);
    tracep->declArray(c+71,"W", false,-1, 255,0);
    tracep->declArray(c+233,"Y", false,-1, 255,0);
    tracep->declBit(c+241,"mem_w_en", false,-1);
    tracep->declBus(c+242,"mem_addr", false,-1, 31,0);
    tracep->declBit(c+243,"done", false,-1);
    tracep->declBus(c+219,"i", false,-1, 31,0);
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
    bufp->fullIData(oldp+1,(vlSelf->pe_top__DOT__im2col__DOT__addr_wr_reg),32);
    bufp->fullIData(oldp+2,(vlSelf->pe_top__DOT__im2col__DOT__data_wr_reg),32);
    bufp->fullBit(oldp+3,(vlSelf->pe_top__DOT__mem_wr_en));
    bufp->fullIData(oldp+4,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                            [0U][0U][0U][0U]),32);
    bufp->fullIData(oldp+5,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                            [0U][0U][0U][1U]),32);
    bufp->fullIData(oldp+6,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                            [0U][0U][0U][2U]),32);
    bufp->fullIData(oldp+7,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                            [0U][0U][0U][3U]),32);
    bufp->fullIData(oldp+8,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                            [0U][1U][0U][0U]),32);
    bufp->fullIData(oldp+9,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                            [0U][1U][0U][1U]),32);
    bufp->fullIData(oldp+10,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][2U]),32);
    bufp->fullIData(oldp+11,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][1U][0U][3U]),32);
    bufp->fullIData(oldp+12,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][0U]),32);
    bufp->fullIData(oldp+13,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][1U]),32);
    bufp->fullIData(oldp+14,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][2U]),32);
    bufp->fullIData(oldp+15,(vlSelf->pe_top__DOT__im2col__DOT__feature_map
                             [0U][2U][0U][3U]),32);
    bufp->fullBit(oldp+16,(vlSelf->pe_top__DOT__im2col__DOT__n_cnt));
    bufp->fullCData(oldp+17,(vlSelf->pe_top__DOT__im2col__DOT__h_cnt),2);
    bufp->fullBit(oldp+18,(vlSelf->pe_top__DOT__im2col__DOT__w_cnt));
    bufp->fullCData(oldp+19,(vlSelf->pe_top__DOT__im2col__DOT__c_cnt),2);
    bufp->fullBit(oldp+20,(vlSelf->pe_top__DOT__im2col__DOT__n_s));
    bufp->fullCData(oldp+21,(vlSelf->pe_top__DOT__im2col__DOT__oh_cnt),2);
    bufp->fullBit(oldp+22,(vlSelf->pe_top__DOT__im2col__DOT__ow_cnt));
    bufp->fullBit(oldp+23,(vlSelf->pe_top__DOT__im2col__DOT__fh_cnt));
    bufp->fullBit(oldp+24,(vlSelf->pe_top__DOT__im2col__DOT__fw_cnt));
    bufp->fullCData(oldp+25,(vlSelf->pe_top__DOT__im2col__DOT__ch_cnt),2);
    bufp->fullBit(oldp+26,(vlSelf->pe_top__DOT__im2col__DOT__fh_w_cnt));
    bufp->fullBit(oldp+27,(vlSelf->pe_top__DOT__im2col__DOT__fw_w_cnt));
    bufp->fullCData(oldp+28,(vlSelf->pe_top__DOT__im2col__DOT__ch_w_cnt),2);
    bufp->fullBit(oldp+29,(vlSelf->pe_top__DOT__im2col__DOT__fn_w));
    bufp->fullBit(oldp+30,(vlSelf->pe_top__DOT__im2col__DOT__fn_s));
    bufp->fullBit(oldp+31,(vlSelf->pe_top__DOT__im2col__DOT__fh_s_cnt));
    bufp->fullBit(oldp+32,(vlSelf->pe_top__DOT__im2col__DOT__fw_s_cnt));
    bufp->fullCData(oldp+33,(vlSelf->pe_top__DOT__im2col__DOT__ch_s_cnt),2);
    bufp->fullIData(oldp+34,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [0U][0U][0U][0U]),32);
    bufp->fullIData(oldp+35,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [0U][0U][0U][1U]),32);
    bufp->fullIData(oldp+36,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [0U][0U][0U][2U]),32);
    bufp->fullIData(oldp+37,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [0U][0U][0U][3U]),32);
    bufp->fullIData(oldp+38,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [1U][0U][0U][0U]),32);
    bufp->fullIData(oldp+39,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [1U][0U][0U][1U]),32);
    bufp->fullIData(oldp+40,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [1U][0U][0U][2U]),32);
    bufp->fullIData(oldp+41,(vlSelf->pe_top__DOT__im2col__DOT__weight_map
                             [1U][0U][0U][3U]),32);
    bufp->fullCData(oldp+42,(vlSelf->pe_top__DOT__im2col__DOT__state),3);
    bufp->fullCData(oldp+43,(vlSelf->pe_top__DOT__im2col__DOT__write_phase),2);
    bufp->fullIData(oldp+44,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_h),32);
    bufp->fullIData(oldp+45,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__src_w),32);
    bufp->fullIData(oldp+46,(vlSelf->pe_top__DOT__im2col__DOT__unnamedblk1__DOT__val),32);
    bufp->fullWData(oldp+47,(vlSelf->pe_top__DOT__X),768);
    bufp->fullWData(oldp+71,(vlSelf->pe_top__DOT__W),256);
    bufp->fullIData(oldp+79,(vlSelf->pe_top__DOT__X_count),32);
    bufp->fullIData(oldp+80,(vlSelf->pe_top__DOT__data_rd),32);
    bufp->fullBit(oldp+81,(vlSelf->pe_top__DOT__rst_im2col));
    bufp->fullBit(oldp+82,(vlSelf->pe_top__DOT__rst_systolic));
    bufp->fullCData(oldp+83,(vlSelf->pe_top__DOT__state),2);
    bufp->fullBit(oldp+84,(vlSelf->pe_top__DOT__rst_n));
    bufp->fullCData(oldp+85,(vlSelf->pe_top__DOT__rst_cnt),2);
    bufp->fullIData(oldp+86,(vlSelf->pe_top__DOT__ph),32);
    bufp->fullIData(oldp+87,(vlSelf->pe_top__DOT__pc),32);
    bufp->fullWData(oldp+88,(vlSelf->pe_top__DOT__X_buffer[0]),768);
    bufp->fullWData(oldp+112,(vlSelf->pe_top__DOT__X_buffer[1]),768);
    bufp->fullWData(oldp+136,(vlSelf->pe_top__DOT__X_buffer[2]),768);
    bufp->fullWData(oldp+160,(vlSelf->pe_top__DOT__X_buffer[3]),768);
    bufp->fullWData(oldp+184,(vlSelf->pe_top__DOT__W_buffer[0]),256);
    bufp->fullWData(oldp+192,(vlSelf->pe_top__DOT__W_buffer[1]),256);
    bufp->fullWData(oldp+200,(vlSelf->pe_top__DOT__W_buffer[2]),256);
    bufp->fullWData(oldp+208,(vlSelf->pe_top__DOT__W_buffer[3]),256);
    bufp->fullBit(oldp+216,(vlSelf->clk));
    bufp->fullIData(oldp+217,(vlSelf->pe_top__DOT__im2col__DOT__addr_rd_reg),32);
    bufp->fullBit(oldp+218,(vlSelf->pe_top__DOT__im2col_done));
    bufp->fullIData(oldp+219,(vlSelf->pe_top__DOT__systolic_array__DOT__i),32);
    bufp->fullIData(oldp+220,(0x18U),32);
    bufp->fullIData(oldp+221,(0x48U),32);
    bufp->fullIData(oldp+222,(8U),32);
    bufp->fullIData(oldp+223,(4U),32);
    bufp->fullIData(oldp+224,(3U),32);
    bufp->fullIData(oldp+225,(1U),32);
    bufp->fullIData(oldp+226,(2U),32);
    bufp->fullIData(oldp+227,(0x20U),32);
    bufp->fullIData(oldp+228,(0x5000U),32);
    bufp->fullIData(oldp+229,(0U),32);
    bufp->fullIData(oldp+230,(0x1000U),32);
    bufp->fullIData(oldp+231,(0x2000U),32);
    bufp->fullIData(oldp+232,(0x3000U),32);
    bufp->fullWData(oldp+233,(vlSelf->pe_top__DOT__Y),256);
    bufp->fullBit(oldp+241,(vlSelf->pe_top__DOT__mem_w_en));
    bufp->fullIData(oldp+242,(vlSelf->pe_top__DOT__mem_addr),32);
    bufp->fullBit(oldp+243,(vlSelf->pe_top__DOT__systolic_done));
    bufp->fullIData(oldp+244,(vlSelf->pe_top__DOT__pi),32);
    bufp->fullIData(oldp+245,(vlSelf->pe_top__DOT__pw),32);
    bufp->fullIData(oldp+246,(0U),32);
    bufp->fullCData(oldp+247,(0U),3);
    bufp->fullCData(oldp+248,(1U),3);
    bufp->fullCData(oldp+249,(2U),3);
    bufp->fullCData(oldp+250,(3U),3);
    bufp->fullCData(oldp+251,(4U),3);
    bufp->fullCData(oldp+252,(5U),3);
    bufp->fullCData(oldp+253,(6U),3);
    bufp->fullCData(oldp+254,(7U),3);
    bufp->fullIData(oldp+255,(vlSelf->pe_top__DOT__im2col__DOT__pi),32);
    bufp->fullIData(oldp+256,(vlSelf->pe_top__DOT__im2col__DOT__ph),32);
    bufp->fullIData(oldp+257,(vlSelf->pe_top__DOT__im2col__DOT__pw),32);
    bufp->fullIData(oldp+258,(vlSelf->pe_top__DOT__im2col__DOT__pc),32);
    bufp->fullCData(oldp+259,(1U),2);
    bufp->fullCData(oldp+260,(2U),2);
    bufp->fullCData(oldp+261,(3U),2);
    bufp->fullIData(oldp+262,(3U),32);
    bufp->fullIData(oldp+263,(4U),32);
}
