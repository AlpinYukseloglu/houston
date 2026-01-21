"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Optimized kernel using SIMD vectorization with software pipelining.
        """
        # Header variables
        init_vars = [
            "rounds", "n_nodes", "batch_size", "forest_height",
            "forest_values_p", "inp_indices_p", "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)

        # Load header values
        tmp_addr = self.alloc_scratch("header_tmp")
        for i, v in enumerate(init_vars):
            self.instrs.append({"load": [("const", tmp_addr, i)]})
            self.instrs.append({"load": [("load", self.scratch[v], tmp_addr)]})

        # Scalar constants
        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        # Vector scratch space
        NUM_UNROLL = 16
        vec_idx_arr = [self.alloc_scratch(f"vec_idx{i}", VLEN) for i in range(NUM_UNROLL)]
        vec_val_arr = [self.alloc_scratch(f"vec_val{i}", VLEN) for i in range(NUM_UNROLL)]
        vec_node_arr = [self.alloc_scratch(f"vec_node{i}", VLEN) for i in range(NUM_UNROLL)]
        vec_tmp_arr = [[self.alloc_scratch(f"vec_tmp{i}_1", VLEN), self.alloc_scratch(f"vec_tmp{i}_2", VLEN)] for i in range(NUM_UNROLL)]
        base_idx_arr = [self.alloc_scratch(f"base_idx{i}") for i in range(NUM_UNROLL)]
        base_val_arr = [self.alloc_scratch(f"base_val{i}") for i in range(NUM_UNROLL)]
        node_addrs_arr = [[self.alloc_scratch(f"node_addr{u}_{i}") for i in range(VLEN)] for u in range(NUM_UNROLL)]

        # Pre-broadcast vector constants
        vec_one = self.alloc_scratch("vec_one", VLEN)
        vec_two = self.alloc_scratch("vec_two", VLEN)
        vec_n_nodes = self.alloc_scratch("vec_n_nodes", VLEN)

        # Pre-broadcast hash constants
        vec_hash_consts = []
        for i, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            const1_vec = self.alloc_scratch(f"vec_hash_c1_{i}", VLEN)
            const3_vec = self.alloc_scratch(f"vec_hash_c3_{i}", VLEN)
            vec_hash_consts.append((self.scratch_const(val1), self.scratch_const(val3), const1_vec, const3_vec))

        # Loop counters
        loop_counter = self.alloc_scratch("loop_counter")
        batch_counter = self.alloc_scratch("batch_counter")
        total_rounds = self.alloc_scratch("total_rounds")
        vec_batches = self.alloc_scratch("vec_batches")
        cmp_result = self.alloc_scratch("cmp_result")
        offset_consts = [self.scratch_const(i * VLEN) for i in range(NUM_UNROLL + 1)]

        # Initialize vector constants
        self.instrs.append({"valu": [
            ("vbroadcast", vec_one, one_const),
            ("vbroadcast", vec_two, two_const),
            ("vbroadcast", vec_n_nodes, self.scratch["n_nodes"]),
        ]})
        for i in range(0, 6, 3):
            ops = []
            for j in range(3):
                if i + j < 6:
                    scalar1, scalar3, vec1, vec3 = vec_hash_consts[i + j]
                    ops.extend([("vbroadcast", vec1, scalar1), ("vbroadcast", vec3, scalar3)])
            self.instrs.append({"valu": ops})

        self.add("flow", ("pause",))

        # Initialize loop
        self.instrs.append({"load": [("const", loop_counter, 0), ("const", total_rounds, rounds)]})
        self.instrs.append({"load": [("const", vec_batches, batch_size // VLEN // NUM_UNROLL)]})

        outer_loop_start = len(self.instrs)
        self.instrs.append({"load": [("const", batch_counter, 0)]})

        inner_loop_start = len(self.instrs)

        # Compute base addresses
        self.instrs.append({"alu": [("*", tmp_addr, batch_counter, offset_consts[NUM_UNROLL])]})
        self.instrs.append({"alu": [
            ("+", base_idx_arr[0], self.scratch["inp_indices_p"], tmp_addr),
            ("+", base_val_arr[0], self.scratch["inp_values_p"], tmp_addr),
        ]})
        for u in range(1, NUM_UNROLL, 6):
            ops = []
            for i in range(min(6, NUM_UNROLL - u)):
                ops.extend([
                    ("+", base_idx_arr[u + i], base_idx_arr[0], offset_consts[u + i]),
                    ("+", base_val_arr[u + i], base_val_arr[0], offset_consts[u + i]),
                ])
            self.instrs.append({"alu": ops})

        # Vector loads with address computation overlap
        self.instrs.append({"load": [("vload", vec_idx_arr[0], base_idx_arr[0]), ("vload", vec_val_arr[0], base_val_arr[0])]})
        for u in range(1, NUM_UNROLL):
            self.instrs.append({
                "load": [("vload", vec_idx_arr[u], base_idx_arr[u]), ("vload", vec_val_arr[u], base_val_arr[u])],
                "alu": [("+", node_addrs_arr[u-1][i], self.scratch["forest_values_p"], vec_idx_arr[u-1] + i) for i in range(VLEN)]
            })
        self.instrs.append({"alu": [("+", node_addrs_arr[NUM_UNROLL-1][i], self.scratch["forest_values_p"], vec_idx_arr[NUM_UNROLL-1] + i) for i in range(VLEN)]})

        # Software pipelining: GROUP_SIZE=3
        GROUP_SIZE = 3
        load_queue = [(u, i) for u in range(NUM_UNROLL) for i in range(0, VLEN, 2)]
        load_ptr = 0

        def get_load_instr():
            nonlocal load_ptr
            if load_ptr < len(load_queue):
                u, i = load_queue[load_ptr]
                load_ptr += 1
                return [("load", vec_node_arr[u] + i, node_addrs_arr[u][i]), ("load", vec_node_arr[u] + i + 1, node_addrs_arr[u][i + 1])]
            return None

        # Load first group
        for _ in range(GROUP_SIZE * (VLEN // 2)):
            loads = get_load_instr()
            if loads:
                self.instrs.append({"load": loads})

        # XOR first group
        self.instrs.append({"valu": [("^", vec_val_arr[i], vec_val_arr[i], vec_node_arr[i]) for i in range(GROUP_SIZE)]})
        processed_batches = GROUP_SIZE
        last_xor_start = 0

        # Pipeline: hash previous group while loading next
        while processed_batches < NUM_UNROLL:
            group_start = processed_batches
            group_end = min(processed_batches + GROUP_SIZE, NUM_UNROLL)
            group_count = group_end - group_start

            for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
                _, _, vec_c1, vec_c3 = vec_hash_consts[hi]
                batch_ops = []
                for i in range(group_start - GROUP_SIZE, group_start):
                    if i >= 0:
                        batch_ops.extend([(op1, vec_tmp_arr[i][0], vec_val_arr[i], vec_c1), (op3, vec_tmp_arr[i][1], vec_val_arr[i], vec_c3)])
                instr = {"valu": batch_ops} if batch_ops else {}
                loads = get_load_instr()
                if loads:
                    instr["load"] = loads
                if instr:
                    self.instrs.append(instr)

                combine_ops = [(op2, vec_val_arr[i], vec_tmp_arr[i][0], vec_tmp_arr[i][1]) for i in range(group_start - GROUP_SIZE, group_start) if i >= 0]
                instr = {"valu": combine_ops} if combine_ops else {}
                loads = get_load_instr()
                if loads:
                    instr["load"] = loads
                if instr:
                    self.instrs.append(instr)

            while load_ptr < group_end * (VLEN // 2):
                loads = get_load_instr()
                if loads:
                    self.instrs.append({"load": loads})
                else:
                    break

            self.instrs.append({"valu": [("^", vec_val_arr[group_start + i], vec_val_arr[group_start + i], vec_node_arr[group_start + i]) for i in range(group_count)]})
            last_xor_start = group_start
            processed_batches = group_end

        # Final hash
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            _, _, vec_c1, vec_c3 = vec_hash_consts[hi]
            batch_ops = []
            for i in range(last_xor_start, NUM_UNROLL):
                batch_ops.extend([(op1, vec_tmp_arr[i][0], vec_val_arr[i], vec_c1), (op3, vec_tmp_arr[i][1], vec_val_arr[i], vec_c3)])
            self.instrs.append({"valu": batch_ops})
            self.instrs.append({"valu": [(op2, vec_val_arr[i], vec_tmp_arr[i][0], vec_tmp_arr[i][1]) for i in range(last_xor_start, NUM_UNROLL)]})

        # Index computation (6 batches at a time)
        for u in range(0, NUM_UNROLL, 6):
            ops = []
            for g in range(min(2, (NUM_UNROLL - u + 2) // 3)):
                base = u + g * 3
                ops.extend([("&", vec_tmp_arr[base + i][0], vec_val_arr[base + i], vec_one) for i in range(min(3, NUM_UNROLL - base))])
            self.instrs.append({"valu": ops})
        for u in range(0, NUM_UNROLL, 6):
            ops = []
            for g in range(min(2, (NUM_UNROLL - u + 2) // 3)):
                base = u + g * 3
                ops.extend([("+", vec_tmp_arr[base + i][0], vec_tmp_arr[base + i][0], vec_one) for i in range(min(3, NUM_UNROLL - base))])
            self.instrs.append({"valu": ops})
        for u in range(0, NUM_UNROLL, 6):
            ops = []
            for g in range(min(2, (NUM_UNROLL - u + 2) // 3)):
                base = u + g * 3
                ops.extend([("multiply_add", vec_idx_arr[base + i], vec_idx_arr[base + i], vec_two, vec_tmp_arr[base + i][0]) for i in range(min(3, NUM_UNROLL - base))])
            self.instrs.append({"valu": ops})
        for u in range(0, NUM_UNROLL, 6):
            ops = []
            for g in range(min(2, (NUM_UNROLL - u + 2) // 3)):
                base = u + g * 3
                ops.extend([("<", vec_tmp_arr[base + i][0], vec_idx_arr[base + i], vec_n_nodes) for i in range(min(3, NUM_UNROLL - base))])
            self.instrs.append({"valu": ops})
        for u in range(0, NUM_UNROLL, 6):
            ops = []
            for g in range(min(2, (NUM_UNROLL - u + 2) // 3)):
                base = u + g * 3
                ops.extend([("*", vec_idx_arr[base + i], vec_idx_arr[base + i], vec_tmp_arr[base + i][0]) for i in range(min(3, NUM_UNROLL - base))])
            self.instrs.append({"valu": ops})

        # Stores with loop increment
        self.instrs.append({"store": [("vstore", base_idx_arr[0], vec_idx_arr[0]), ("vstore", base_val_arr[0], vec_val_arr[0])], "flow": [("add_imm", batch_counter, batch_counter, 1)]})
        for u in range(1, NUM_UNROLL):
            self.instrs.append({"store": [("vstore", base_idx_arr[u], vec_idx_arr[u]), ("vstore", base_val_arr[u], vec_val_arr[u])]})

        # Loop control
        self.instrs.append({"alu": [("<", cmp_result, batch_counter, vec_batches)]})
        self.instrs.append({"flow": [("cond_jump", cmp_result, inner_loop_start)]})
        self.instrs.append({"flow": [("add_imm", loop_counter, loop_counter, 1)]})
        self.instrs.append({"alu": [("<", cmp_result, loop_counter, total_rounds)]})
        self.instrs.append({"flow": [("cond_jump", cmp_result, outer_loop_start)]})
        self.instrs.append({"flow": [("pause",)]})

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
