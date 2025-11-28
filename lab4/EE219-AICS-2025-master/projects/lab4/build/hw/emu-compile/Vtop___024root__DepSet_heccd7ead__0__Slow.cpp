// Verilated -*- C++ -*-
// DESCRIPTION: Verilator output: Design implementation internals
// See Vtop.h for the primary calling header

#include "verilated.h"
#include "verilated_dpi.h"

#include "Vtop___024root.h"

VL_ATTR_COLD void Vtop___024root___eval_static(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_static\n"); );
}

VL_ATTR_COLD void Vtop___024root___eval_initial__TOP(Vtop___024root* vlSelf);

VL_ATTR_COLD void Vtop___024root___eval_initial(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_initial\n"); );
    // Body
    Vtop___024root___eval_initial__TOP(vlSelf);
    vlSelf->__Vm_traceActivity[2U] = 1U;
    vlSelf->__Vm_traceActivity[1U] = 1U;
    vlSelf->__Vm_traceActivity[0U] = 1U;
    vlSelf->__Vtrigrprev__TOP__clk = vlSelf->clk;
}

VL_ATTR_COLD void Vtop___024root___eval_initial__TOP(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_initial__TOP\n"); );
    // Body
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__i = 8U;
}

VL_ATTR_COLD void Vtop___024root___eval_final(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_final\n"); );
}

VL_ATTR_COLD void Vtop___024root___eval_triggers__stl(Vtop___024root* vlSelf);
#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__stl(Vtop___024root* vlSelf);
#endif  // VL_DEBUG
VL_ATTR_COLD void Vtop___024root___eval_stl(Vtop___024root* vlSelf);

VL_ATTR_COLD void Vtop___024root___eval_settle(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_settle\n"); );
    // Init
    CData/*0:0*/ __VstlContinue;
    // Body
    vlSelf->__VstlIterCount = 0U;
    __VstlContinue = 1U;
    while (__VstlContinue) {
        __VstlContinue = 0U;
        Vtop___024root___eval_triggers__stl(vlSelf);
        if (vlSelf->__VstlTriggered.any()) {
            __VstlContinue = 1U;
            if (VL_UNLIKELY((0x64U < vlSelf->__VstlIterCount))) {
#ifdef VL_DEBUG
                Vtop___024root___dump_triggers__stl(vlSelf);
#endif
                VL_FATAL_MT("/home/ubuntu/hw/lab4/EE219-AICS-2025-master/projects/lab4/src/vsrc/top.v", 3, "", "Settle region did not converge.");
            }
            vlSelf->__VstlIterCount = ((IData)(1U) 
                                       + vlSelf->__VstlIterCount);
            Vtop___024root___eval_stl(vlSelf);
        }
    }
}

#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__stl(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___dump_triggers__stl\n"); );
    // Body
    if ((1U & (~ (IData)(vlSelf->__VstlTriggered.any())))) {
        VL_DBG_MSGF("         No triggers active\n");
    }
    if (vlSelf->__VstlTriggered.at(0U)) {
        VL_DBG_MSGF("         'stl' region trigger index 0 is active: Internal 'stl' trigger - first iteration\n");
    }
}
#endif  // VL_DEBUG

void Vtop___024root___ico_sequent__TOP__0(Vtop___024root* vlSelf);

VL_ATTR_COLD void Vtop___024root___eval_stl(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___eval_stl\n"); );
    // Body
    if (vlSelf->__VstlTriggered.at(0U)) {
        Vtop___024root___ico_sequent__TOP__0(vlSelf);
        vlSelf->__Vm_traceActivity[2U] = 1U;
        vlSelf->__Vm_traceActivity[1U] = 1U;
        vlSelf->__Vm_traceActivity[0U] = 1U;
    }
}

#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__ico(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___dump_triggers__ico\n"); );
    // Body
    if ((1U & (~ (IData)(vlSelf->__VicoTriggered.any())))) {
        VL_DBG_MSGF("         No triggers active\n");
    }
    if (vlSelf->__VicoTriggered.at(0U)) {
        VL_DBG_MSGF("         'ico' region trigger index 0 is active: Internal 'ico' trigger - first iteration\n");
    }
}
#endif  // VL_DEBUG

#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__act(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___dump_triggers__act\n"); );
    // Body
    if ((1U & (~ (IData)(vlSelf->__VactTriggered.any())))) {
        VL_DBG_MSGF("         No triggers active\n");
    }
    if (vlSelf->__VactTriggered.at(0U)) {
        VL_DBG_MSGF("         'act' region trigger index 0 is active: @(posedge clk)\n");
    }
}
#endif  // VL_DEBUG

#ifdef VL_DEBUG
VL_ATTR_COLD void Vtop___024root___dump_triggers__nba(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___dump_triggers__nba\n"); );
    // Body
    if ((1U & (~ (IData)(vlSelf->__VnbaTriggered.any())))) {
        VL_DBG_MSGF("         No triggers active\n");
    }
    if (vlSelf->__VnbaTriggered.at(0U)) {
        VL_DBG_MSGF("         'nba' region trigger index 0 is active: @(posedge clk)\n");
    }
}
#endif  // VL_DEBUG

VL_ATTR_COLD void Vtop___024root___ctor_var_reset(Vtop___024root* vlSelf) {
    if (false && vlSelf) {}  // Prevent unused
    Vtop__Syms* const __restrict vlSymsp VL_ATTR_UNUSED = vlSelf->vlSymsp;
    VL_DEBUG_IF(VL_DBG_MSGF("+    Vtop___024root___ctor_var_reset\n"); );
    // Body
    vlSelf->clk = VL_RAND_RESET_I(1);
    vlSelf->rst = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__inst = VL_RAND_RESET_Q(64);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__ram_dout = VL_RAND_RESET_I(32);
    VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__vram_dout);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_opcode = VL_RAND_RESET_I(5);
    VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v1);
    VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_v2);
    VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__valu_result);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_ren = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_wen = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_addr = VL_RAND_RESET_I(32);
    VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vmem_din);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_sel = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_addr = VL_RAND_RESET_I(5);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vid_wb_f_rs1 = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_addr = VL_RAND_RESET_I(5);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_rs1_data = VL_RAND_RESET_I(32);
    VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_vs_data);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_w_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__rd_addr = VL_RAND_RESET_I(5);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is2_wb_from_vr = VL_RAND_RESET_I(1);
    VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__v_data);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_addr = VL_RAND_RESET_I(5);
    VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs1_data);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_addr = VL_RAND_RESET_I(5);
    VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vs2_data);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_opcode = VL_RAND_RESET_I(5);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_1 = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__operand_2 = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__branch_offset = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__jump_offset = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_ren = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_wen = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_sel = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__id_wb_addr = VL_RAND_RESET_I(5);
    VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__vr_data);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__control_pc = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__alu_result = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__mem_din = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_wb_addr = VL_RAND_RESET_I(5);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_addr = VL_RAND_RESET_I(5);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs1_data = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_en = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_addr = VL_RAND_RESET_I(5);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__is1_rs2_data = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__pc = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI_IF__DOT__addr = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ID__DOT____VdfgExtracted_h505d93b6__0 = VL_RAND_RESET_I(1);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__i = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 8; ++__Vi0) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v1[__Vi0] = VL_RAND_RESET_I(32);
    }
    for (int __Vi0 = 0; __Vi0 < 8; ++__Vi0) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_v2[__Vi0] = VL_RAND_RESET_I(32);
    }
    for (int __Vi0 = 0; __Vi0 < 8; ++__Vi0) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_ALU__DOT__lane_out[__Vi0] = VL_RAND_RESET_I(32);
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__i = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 32; ++__Vi0) {
        VL_RAND_RESET_W(256, vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__V_REG__DOT__regfile[__Vi0]);
    }
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__SI_ID__DOT____VdfgExtracted_h28d08421__0 = VL_RAND_RESET_I(32);
    vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__i = VL_RAND_RESET_I(32);
    for (int __Vi0 = 0; __Vi0 < 32; ++__Vi0) {
        vlSelf->top__DOT__gen_two_issue__DOT__top_two_issue_inst__DOT__rvcpu_two_issue__DOT__MI2_REG__DOT__regfile[__Vi0] = VL_RAND_RESET_I(32);
    }
    vlSelf->__Vfunc_ram_read_helper__0__Vfuncout = 0;
    vlSelf->__Vfunc_ram_read_helper__1__Vfuncout = 0;
    vlSelf->__Vfunc_ram_read_helper__2__Vfuncout = 0;
    vlSelf->__Vfunc_ram_read_helper__4__Vfuncout = 0;
    vlSelf->__Vfunc_ram_read_helper__5__Vfuncout = 0;
    vlSelf->__Vfunc_ram_read_helper__6__Vfuncout = 0;
    vlSelf->__Vfunc_ram_read_helper__7__Vfuncout = 0;
    vlSelf->__Vfunc_ram_read_helper__8__Vfuncout = 0;
    vlSelf->__Vfunc_ram_read_helper__9__Vfuncout = 0;
    vlSelf->__Vfunc_ram_read_helper__10__Vfuncout = 0;
    vlSelf->__Vfunc_ram_read_helper__11__Vfuncout = 0;
    vlSelf->__Vtrigrprev__TOP__clk = VL_RAND_RESET_I(1);
    for (int __Vi0 = 0; __Vi0 < 3; ++__Vi0) {
        vlSelf->__Vm_traceActivity[__Vi0] = 0;
    }
}
