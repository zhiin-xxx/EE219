; =======================================
; task1_2
; =======================================
; load matrix_A base-address 0x80100000 to the register x5 
; ( the immediate number is already shifted 12-bits here )
lui     x1,     524544          ; x1 = 0x80100000 A
lui     x2,     525312          ; x2 = 0x80400000 B.T
lui     x3,     525568          ; x3 = 0x80500000 C
lui     x4,     526080          ; x4 = 0x80700000 D
lui     x17,    526336          ; x17= 0x80800000 D.T
addi    x5,     zero,   8        ; x5 = 8
addi    x10,    zero,   0        ; x10 =0....i
addi    x20,    zero,   5
addi    x21,    zero,   2
compare1:
blt     x10,    x5,    outer_loop
jal     zero,   end_o_loop
outer_loop:
addi    x11,    zero,   0           ; x11 =0....j
compare2:
blt     x11,    x5,    inner_loop
jal     zero,   end_i_loop
inner_loop:
addi    x12,    zero,   0           ; x12 =0...k
addi    x6,     zero,   0           ; x6 =0 partial sum
sll    x13,    x10,    x20          ; x13=8*i *4
sll    x14,    x11,    x20          ; x14=8*j *4
sll    x15,    x11,    x21          ; x15=j *4
sll    x19,    x10,    x21          ; x15=i *4
add     x7,     x1,     x13         ; x7 = A[i][]
add     x8,     x2,     x14         ; x8 = B.T[j][]
add     x9,     x3,     x13         ; x9 = C[i][]
add     x9,     x9,     x15         ; x9 = C[i][j]
add     x16,    x4,     x13         ; x16 = D[i][]
add     x16,    x16,    x15         ; x16 = D[i][j]  
add     x18,    x17,    x14         ; x16 = D.T[j][i]
add     x18,    x18,    x19         ; x16 = D[j][i] 
lw      x9,     0(x9)
compare3:
blt     x12,    x5,    element_loop
jal     zero,   end_e_loop
element_loop:
lw      x13,     0(x7)               ; x13 = A[i][k]
lw      x14,     0(x8)               ; x14 = B.T[j][k]
mul     x15,     x13,     x14        ; x15 = A[i][k]*B.T[j][k]
add     x6,     x6,     x15          ;
addi    x7,     x7,     4
addi    x8,     x8,     4
addi    x12,    x12,    1           ; j++
jal     zero,   compare3
end_e_loop:
add     x6,     x6,     x9
sw      x6,     0(x16)               ; D[i][j] = x6
sw      x6,     0(x18)               ; D.T[i][j] = x6
addi    x11,    x11,    1           ; j++
jal     zero,   compare2
end_i_loop:
addi    x10,    x10,    1           ; i++
jal     zero,   compare1
end_o_loop:
