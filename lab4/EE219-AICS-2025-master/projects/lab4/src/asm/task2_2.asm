; =======================================
; task1_2
; =======================================
; load matrix_A base-address 0x80100000 to the register x5 
; ( the immediate number is already shifted 12-bits here )
lui     x1,     524544          ;  nop                                     ;
lui     x2,     525312          ;  nop                                     ;
lui     x3,     525568          ;  nop                                     ;
lui     x4,     526080          ;  nop                                     ;
lui     x17,    526336          ;  nop                                     ;
addi    x5,     zero,   8       ;  nop                                     ;
addi    x10,    zero,   0       ;  nop                                     ;
addi    x20,    zero,   5       ;  nop                                     ;
addi    x21,    zero,   2       ;  nop                                     ;
compare1:
blt     x10,    x5,    outer_loop   ;  nop                                     ;
jal     zero,   end_o_loop          ;  nop                                     ;
outer_loop:                 
addi    x11,    zero,   0           ;  nop                                     ;
compare2:
blt     x11,    x5,    inner_loop   ;  nop                                     ;
jal     zero,   end_i_loop          ;  nop                                     ;
inner_loop:
addi    x6,     zero,   0           ;  nop                                     ;
sll    x13,    x10,    x20          ;  nop                                     ;
sll    x14,    x11,    x20          ;  nop                                     ;
sll    x15,    x11,    x21          ;  nop                                     ;
sll    x19,    x10,    x21          ;  nop                                     ;
add     x7,     x1,     x13         ;  nop                                     ;
add     x8,     x2,     x14         ;  nop                                     ;
add     x9,     x3,     x13         ;  nop                                     ;
add     x9,     x9,     x15         ;  nop                                     ; 
add     x16,    x4,     x13         ;  nop                                     ;
add     x16,    x16,    x15         ;  nop                                     ;
add     x18,    x17,    x14         ;  nop                                     ;
add     x18,    x18,    x19         ;  nop                                     ;
lw      x9,     0(x9)               ;  nop                                     ;
nop                                 ;  vle32.v vx1,    x7,     1               ;
nop                                 ;  vle32.v vx2,    x8,     1               ;
nop                                 ;  vmul.vv vx3,    vx1,    vx2,    1       ;
nop                                 ;  vredsum.vs vx4, vx3,    vx0,    1       ;
nop                                 ;  vmv.x.s x6,     vx4,    vx0,    1       ;
add     x6,     x6,     x9          ;  nop                                     ;
sw      x6,     0(x16)              ;  nop                                     ;
sw      x6,     0(x18)              ;  nop                                     ;
addi    x11,    x11,    1           ;  nop                                     ;
jal     zero,   compare2            ;  nop                                     ;
end_i_loop:         
addi    x10,    x10,    1           ;  nop                                     ;
jal     zero,   compare1            ;  nop                                     ;
end_o_loop:
