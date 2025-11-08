`timescale 1ns / 1ps

module systolic_array#(
  parameter ARRAY_SIZE_M_MAX         = 31,
  parameter ARRAY_SIZE_N_MAX         = 31,
  parameter ARRAY_SIZE_K_MAX         = 31,
  parameter DATA_WIDTH  = 32
) (
  input                                     clk,
  input                                     rst_n,
  input  [31:0]                             M,
  input  [31:0]                             N,
  input  [31:0]                             K,
  input  [DATA_WIDTH*ARRAY_SIZE_M_MAX-1:0]  X,
  input  [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0]  W,
  output [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0]  Y,
  output                                    mem_w_en,
  output [31:0]                             mem_addr,
  output                                    done
);
  // genvar i,j;

  // // Registers for outputs and memory interface
  // reg [DATA_WIDTH*ARRAY_SIZE_K_MAX-1:0] Y_reg;
  // reg internal_mem_w_en;
  // reg [31:0] internal_mem_addr;
  // reg internal_done;

  // // Write FSM state
  // reg write_active;
  // reg [31:0] write_count; // counts writes within a row (0..N-1)
  // reg row_ready; // flag set when a bottom-row capture occurred

  // // Expose outputs
  // assign Y = Y_reg;
  // assign mem_w_en = internal_mem_w_en;
  // assign mem_addr = internal_mem_addr;
  // assign done = internal_done;

  // // Generate PEs and capture bottom-row y_out into Y_reg slices
  // generate
  //   for(int i=0;i<ARRAY_SIZE_M_MAX;i=i+1) begin:pe_row
  //     for(int j=0;j<ARRAY_SIZE_K_MAX;j=j+1) begin:pe_col
  //       wire [DATA_WIDTH-1:0] x_in, w_in, y_in;
  //       wire [DATA_WIDTH-1:0] x_out, w_out, y_out;
  //       wire output_en;
  //       wire bypass;
  //       assign x_in = (j==0) ? X[DATA_WIDTH*(i+1)-1:DATA_WIDTH*i] : pe_row[i].pe_col[j-1].x_out;
  //       assign w_in = (i==0) ? W[DATA_WIDTH*(j+1)-1:DATA_WIDTH*j] : pe_row[i-1].pe_col[j].w_out;
  //       assign y_in = (i==0) ? {DATA_WIDTH{1'b0}} : pe_row[i-1].pe_col[j].y_out;
  //       assign output_en = (i < M && j < N) ? 1'b1 : 1'b0;
  //       assign bypass = (i==0) ? 1'b1 : 1'b0;
  //       pe #(
  //         .DATA_WIDTH(DATA_WIDTH)
  //       ) PE (
  //         .clk(clk),
  //         .rst_n(rst_n),
  //         .output_en(output_en),
  //         .bypass(bypass),
  //         .y_in(y_in),
  //         .x_in(x_in),
  //         .w_in(w_in),
  //         .x_out(x_out),
  //         .w_out(w_out),
  //         .y_out(y_out)
  //       );

  //       // Capture bottom-row outputs into Y_reg (synchronous, async reset)
  //       if (i == (ARRAY_SIZE_M_MAX - ARRAY_SIZE_M_MAX) /* placeholder, replaced below */) begin
  //         // unreachable, keep generate structure consistent
  //       end

  //       // When this PE is on the bottom row for the active M, latch its y_out into Y_reg
  //       // Use a conditional generate to create an always block only for potential bottom rows;
  //       // inside runtime we check i == M-1 before latching.
  //       always @(posedge clk or negedge rst_n) begin
  //         if (!rst_n) begin
  //           // Reset corresponding slice to 0
  //           Y_reg[DATA_WIDTH*(j+1)-1:DATA_WIDTH*j] <= {DATA_WIDTH{1'b0}};
  //         end else begin
  //           if (i == (M - 1)) begin
  //             // Only latch when PE is in active bottom row position and its output_en is true
  //             if (output_en) begin
  //               Y_reg[DATA_WIDTH*(j+1)-1:DATA_WIDTH*j] <= y_out;
  //             end
  //           end
  //         end
  //       end

  //       // For j==0 and i==M-1 create row_ready flag when we capture the first element;
  //       // use separate always block generated only when j==0 to avoid multiple drivers.
  //       if (j == 0) begin
  //         always @(posedge clk or negedge rst_n) begin
  //           if (!rst_n) begin
  //             row_ready <= 1'b0;
  //           end else begin
  //             // Set row_ready when bottom-left PE captures (i==M-1 and output_en)
  //             if (i == (M - 1) && output_en) begin
  //               row_ready <= 1'b1;
  //             end
  //             // row_ready cleared by write FSM when it starts servicing the row
  //             if (write_active)
  //               row_ready <= 1'b0;
  //           end
  //         end
  //       end

  //       // Connect Y output slices for simulation/observability (Y_reg drives module Y)
  //       // (no direct continuous assign to Y here)
  //     end
  //   end
  // endgenerate

  // // Write FSM: when row_ready asserted, write N results one-per-cycle
  // always @(posedge clk or negedge rst_n) begin
  //   if (!rst_n) begin
  //     internal_mem_w_en  <= 1'b0;
  //     internal_mem_addr  <= 32'b0;
  //     internal_done      <= 1'b0;
  //     write_active       <= 1'b0;
  //     write_count        <= 32'b0;
  //   end else begin
  //     // If not currently writing and a row is ready, start writing
  //     if (!write_active && row_ready) begin
  //       write_active <= 1'b1;
  //       write_count <= 32'd0;
  //       internal_mem_w_en <= 1'b1; // start first write this cycle
  //       internal_mem_addr <= internal_mem_addr; // address will increment below on write
  //     end else if (write_active) begin
  //       // Keep asserting mem_w_en while write_count < N
  //       internal_mem_w_en <= 1'b1;
  //       // increment address for each write (one result per cycle)
  //       internal_mem_addr <= internal_mem_addr + 1;
  //       if (write_count + 1 >= N) begin
  //         // finished writing this row
  //         write_active <= 1'b0;
  //         internal_mem_w_en <= 1'b0;
  //         write_count <= 32'b0;
  //       end else begin
  //         write_count <= write_count + 1;
  //       end
  //     end else begin
  //       internal_mem_w_en <= 1'b0;
  //     end

  //     // done when we've written M * N results
  //     if (internal_mem_addr >= (M * N))
  //       internal_done <= 1'b1;
  //     else
  //       internal_done <= 1'b0;
  //   end
  // end

endmodule