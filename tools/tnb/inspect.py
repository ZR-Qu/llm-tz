#!/usr/bin/env python3
import hashlib
import pathlib
import re
import struct
import sys

HEADER = struct.Struct("<8s8I13Q")
SUBMIT = struct.Struct("<5IiQIIQqIi10I")
TASK = struct.Struct("<8IQ")
GEM = struct.Struct("<IIQQQQ")

SUBMIT_NAMES = (
    "flags", "timeout", "task_start", "task_number", "task_counter",
    "priority", "task_obj_addr", "iommu_domain_id", "reserved",
    "task_base_addr", "hw_elapse_time", "core_mask", "fence_fd",
)
TASK_NAMES = (
    "flags", "op_idx", "enable_mask", "int_mask", "int_clear",
    "int_status", "regcfg_amount", "regcfg_offset", "regcmd_addr",
)

ADDRESS_REGISTERS = {
    "a": 0x1070,
    "b": 0x1110,
    "c": 0x4020,
}
COMMAND_TRAILER = (
    0x0000000000000000,
    0x0101000000000014,
    0x0041000000000000,
    0x00810000000D0008,
)
COMMAND_TRAILER_COUNT = len(COMMAND_TRAILER)


def read_capture(path):
    with open(path, "rb") as stream:
        data = stream.read()
    if len(data) < HEADER.size:
        raise ValueError("file is smaller than the capture header")

    fields = HEADER.unpack_from(data)
    if fields[0] != b"RKCAP02\0" or fields[1] != 2:
        raise ValueError("capture is not an RKCAP02 file")

    capture = {
        "version": fields[1],
        "header_size": fields[2],
        "submit_size": fields[3],
        "task_size": fields[4],
        "task_count": fields[5],
        "gem_size": fields[6],
        "gem_count": fields[7],
        "task_offset": fields[9],
        "task_object_size": fields[10],
        "task_object_dma_addr": fields[11],
        "task_object_iova_start": fields[12],
        "command_object_size": fields[13],
        "command_object_dma_addr": fields[14],
        "command_object_iova_start": fields[15],
        "regcmd_offset": fields[16],
        "submit_offset": fields[17],
        "tasks_offset": fields[18],
        "gems_offset": fields[19],
        "task_object_offset": fields[20],
        "command_object_offset": fields[21],
        "data": data,
    }
    if capture["header_size"] != HEADER.size:
        raise ValueError("unsupported capture header size")
    if capture["submit_size"] != SUBMIT.size:
        raise ValueError("unsupported submit size")
    if capture["task_size"] != TASK.size:
        raise ValueError("unsupported task descriptor size")
    if capture["gem_size"] != GEM.size:
        raise ValueError("unsupported GEM metadata size")
    if (capture["command_object_offset"] +
            capture["command_object_size"] != len(data)):
        raise ValueError("capture size does not match its header")
    return capture


def section(capture, name):
    if name == "submit":
        start = capture["submit_offset"]
        size = capture["submit_size"]
    elif name == "tasks":
        start = capture["tasks_offset"]
        size = capture["task_size"] * capture["task_count"]
    elif name == "gems":
        start = capture["gems_offset"]
        size = capture["gem_size"] * capture["gem_count"]
    elif name == "task_object":
        start = capture["task_object_offset"]
        size = capture["task_object_size"]
    else:
        start = capture["command_object_offset"]
        size = capture["command_object_size"]
    return capture["data"][start:start + size]


def show(path, capture):
    print(path)
    for key in (
        "version", "task_count", "gem_count", "task_offset",
        "task_object_size", "task_object_dma_addr",
        "command_object_size", "command_object_dma_addr", "regcmd_offset",
    ):
        value = capture[key]
        is_address = "addr" in key or key.endswith("offset")
        print(f"  {key}={value:#x}" if is_address else f"  {key}={value}")

    submit = SUBMIT.unpack(section(capture, "submit"))
    print("  submit:")
    for name, value in zip(SUBMIT_NAMES, submit[:len(SUBMIT_NAMES)]):
        print(f"    {name}={value:#x}" if "addr" in name else f"    {name}={value}")
    for index in range(5):
        start = len(SUBMIT_NAMES) + index * 2
        print(f"    subcore[{index}]={submit[start]},{submit[start + 1]}")

    print("  tasks:")
    first_task = None
    for index in range(capture["task_count"]):
        task = TASK.unpack_from(section(capture, "tasks"), index * TASK.size)
        if first_task is None:
            first_task = task
        values = ", ".join(
            f"{name}={value:#x}" if name.endswith("mask") or "addr" in name
            else f"{name}={value}"
            for name, value in zip(TASK_NAMES, task)
        )
        print(f"    [{index}] {values}")

    if first_task is not None:
        command_data = section(capture, "command_object")
        trailer_offset = (capture["regcmd_offset"] +
                          first_task[6] * struct.calcsize("<Q"))
        trailer_size = 4 * struct.calcsize("<Q")
        if trailer_offset + trailer_size <= len(command_data):
            print("  command_trailer:")
            for index in range(4):
                raw = struct.unpack_from(
                    "<Q", command_data,
                    trailer_offset + index * struct.calcsize("<Q"))[0]
                print(
                    f"    [{first_task[6] + index}] raw={raw:#018x} "
                    f"tag={raw >> 48:#06x} "
                    f"value={(raw >> 16) & 0xffffffff:#010x} "
                    f"reg={raw & 0xffff:#06x}"
                )

    print("  gems:")
    gem_data = section(capture, "gems")
    gems = []
    for index in range(capture["gem_count"]):
        handle, flags, size, dma_addr, iova_start, iova_size = \
            GEM.unpack_from(gem_data, index * GEM.size)
        gems.append((handle, flags, size, dma_addr, iova_start, iova_size))
        roles = []
        if dma_addr == capture["task_object_dma_addr"]:
            roles.append("task")
        command_addr = capture["command_object_dma_addr"]
        if dma_addr <= command_addr < dma_addr + size:
            roles.append("command")
        role = f" role={'+'.join(roles)}" if roles else ""
        print(
            f"    handle={handle} flags={flags:#x} size={size:#x} "
            f"dma={dma_addr:#x} iova={iova_start:#x}/{iova_size:#x}{role}"
        )

    task = TASK.unpack_from(section(capture, "tasks"), 0)
    print("  command references:")
    command_data = section(capture, "command_object")
    for index in range(task[6]):
        raw = struct.unpack_from("<Q", command_data, index * 8)[0]
        register = raw & 0xffff
        value = (raw >> 16) & 0xffffffff
        tag = raw >> 48
        reference = ""
        for handle, _, size, dma_addr, _, _ in gems:
            if dma_addr <= value < dma_addr + size:
                reference = f" -> handle={handle}+{value - dma_addr:#x}"
                break
        if reference:
            print(
                f"    [{index}] tag={tag:#06x} reg={register:#06x} "
                f"value={value:#010x}{reference}"
            )

    for name in ("submit", "tasks", "gems", "task_object", "command_object"):
        digest = hashlib.sha256(section(capture, name)).hexdigest()
        print(f"  {name}_sha256={digest}")


def ranges(left, right):
    if len(left) != len(right):
        return [f"size differs: {len(left)} != {len(right)}"]
    result = []
    start = None
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b and start is None:
            start = index
        if a == b and start is not None:
            result.append((start, index))
            start = None
    if start is not None:
        result.append((start, len(left)))
    return result


def compare_commands(first, second):
    first_task = TASK.unpack_from(section(first, "tasks"), 0)
    second_task = TASK.unpack_from(section(second, "tasks"), 0)
    count = min(first_task[6], second_task[6])
    left = section(first, "command_object")
    right = section(second, "command_object")
    changes = []
    for index in range(count):
        a = struct.unpack_from("<Q", left, index * 8)[0]
        b = struct.unpack_from("<Q", right, index * 8)[0]
        if a != b:
            changes.append((index, a, b))
    print(f"command entries: {len(changes)} changed")
    for index, a, b in changes:
        a_register = a & 0xffff
        a_value = (a >> 16) & 0xffffffff
        a_tag = a >> 48
        b_register = b & 0xffff
        b_value = (b >> 16) & 0xffffffff
        b_tag = b >> 48
        print(
            f"  [{index}] {a_tag:#06x}/{a_register:#06x}/{a_value:#010x} "
            f"-> {b_tag:#06x}/{b_register:#06x}/{b_value:#010x}"
        )


def c_array(name, values, value_type, width):
    print(f"static const {value_type} {name}[{len(values)}] = {{")
    per_line = 4 if width == 16 else 12
    for start in range(0, len(values), per_line):
        row = values[start:start + per_line]
        rendered = ", ".join(f"0x{value:0{width}x}" for value in row)
        print(f"\t{rendered},")
    print("};")
    print()


def normalized_commands(capture):
    task = TASK.unpack_from(section(capture, "tasks"), 0)
    command_data = section(capture, "command_object")
    command_count = task[6]
    command_blob_count = command_count + COMMAND_TRAILER_COUNT
    command_offset = capture["regcmd_offset"]
    command_blob_size = command_blob_count * struct.calcsize("<Q")
    if command_offset + command_blob_size > len(command_data):
        raise ValueError("command object does not contain the fixed trailer")
    commands = [
        struct.unpack_from(
            "<Q", command_data,
            command_offset + index * struct.calcsize("<Q"))[0]
        for index in range(command_blob_count)
    ]
    if tuple(commands[command_count:]) != COMMAND_TRAILER:
        raise ValueError("command object has an unexpected trailer")

    indices = {}
    addresses = {}
    for index, raw in enumerate(commands[:command_count]):
        register = raw & 0xffff
        for name, expected_register in ADDRESS_REGISTERS.items():
            if register == expected_register:
                if name in indices:
                    raise ValueError(f"duplicate {name} address command")
                indices[name] = index
                addresses[name] = (raw >> 16) & 0xffffffff
                commands[index] = raw & ~(((1 << 32) - 1) << 16)

    if set(indices) != set(ADDRESS_REGISTERS):
        raise ValueError(f"missing address commands: {indices}")
    return task, commands, indices, addresses


def gem_for_address(capture, address):
    gem_data = section(capture, "gems")
    matches = []
    for index in range(capture["gem_count"]):
        gem = GEM.unpack_from(gem_data, index * GEM.size)
        if gem[3] == address:
            matches.append(gem)
    if len(matches) != 1:
        raise ValueError(
            f"address {address:#x} has {len(matches)} exact GEM matches")
    return matches[0]


def emit_template(capture_path, relocated_path, name, logical_sizes):
    capture = read_capture(capture_path)
    relocated = read_capture(relocated_path)
    task, commands, indices, addresses = normalized_commands(capture)
    relocated_task, relocated_commands, relocated_indices, relocated_addresses = \
        normalized_commands(relocated)

    if section(capture, "tasks") != section(relocated, "tasks"):
        raise ValueError("task descriptors changed in relocation capture")
    if task != relocated_task or commands != relocated_commands:
        raise ValueError("non-address command fields changed in relocation capture")
    if indices != relocated_indices:
        raise ValueError("address command indices changed in relocation capture")
    if any(addresses[key] == relocated_addresses[key]
           for key in ADDRESS_REGISTERS):
        raise ValueError("relocation capture did not move every tensor address")

    roles = {"a": "input", "b": "weight", "c": "output"}
    storage_sizes = {}
    for key, role in roles.items():
        base_gem = gem_for_address(capture, addresses[key])
        relocated_gem = gem_for_address(relocated, relocated_addresses[key])
        if base_gem[2] != relocated_gem[2]:
            raise ValueError(f"{role} GEM size changed in relocation capture")
        logical_size = logical_sizes[role]
        storage_size = base_gem[2]
        aligned_size = (logical_size + 4095) & ~4095
        if aligned_size != storage_size:
            raise ValueError(
                f"{role} logical size {logical_size:#x} does not match "
                f"GEM storage size {storage_size:#x}")
        storage_sizes[role] = storage_size

    identifier = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not identifier or identifier[0].isdigit():
        raise ValueError(f"invalid template name: {name}")
    macro = identifier.upper()
    guard = f"TNB_{macro}_TEMPLATE_H"

    print("/* Generated by tools/tnb/inspect.py; do not edit. */")
    print(f"#ifndef {guard}")
    print(f"#define {guard}")
    print()
    print("#include <stdint.h>")
    print()
    print(f"#define TNB_{macro}_COMMAND_COUNT {task[6]}")
    print(f"#define TNB_{macro}_COMMAND_BLOB_COUNT {len(commands)}")
    print(f"#define TNB_{macro}_INTERRUPT_MASK 0x{task[3]:x}")
    for key, role in roles.items():
        role_macro = role.upper()
        print(f"#define TNB_{macro}_{role_macro}_COMMAND {indices[key]}")
        print(f"#define TNB_{macro}_{role_macro}_SIZE {logical_sizes[role]}")
        print(f"#define TNB_{macro}_{role_macro}_STORAGE_SIZE "
              f"{storage_sizes[role]}")
    print()
    print(f"/* capture sha256: {hashlib.sha256(capture['data']).hexdigest()} */")
    print("/* relocation capture sha256: "
          f"{hashlib.sha256(relocated['data']).hexdigest()} */")
    print()
    c_array(f"tnb_{identifier}_command", commands, "uint64_t", 16)
    print(f"#endif /* {guard} */")


def emit_c(capture_path, vector_dir):
    capture = read_capture(capture_path)
    task, commands, indices, _ = normalized_commands(capture)
    command_count = task[6]
    command_blob_count = len(commands)

    vectors = {}
    directory = pathlib.Path(vector_dir)
    for name in ADDRESS_REGISTERS:
        vectors[name] = (directory / f"{name}.bin").read_bytes()
        if not vectors[name] or len(vectors[name]) % 64:
            raise ValueError(f"{name}.bin size must be a non-zero multiple of 64")

    print("/* Generated by tools/tnb/inspect.py; do not edit. */")
    print("#ifndef TNB_VECTOR_H")
    print("#define TNB_VECTOR_H")
    print()
    print("#include <stdint.h>")
    print()
    print(f"#define TNB_COMMAND_COUNT {command_count}")
    print(f"#define TNB_COMMAND_BLOB_COUNT {command_blob_count}")
    print(f"#define TNB_INTERRUPT_MASK 0x{task[3]:x}")
    for name in ADDRESS_REGISTERS:
        print(f"#define TNB_{name.upper()}_COMMAND {indices[name]}")
        print(f"#define TNB_{name.upper()}_SIZE {len(vectors[name])}")
    print()
    for name in ADDRESS_REGISTERS:
        digest = hashlib.sha256(vectors[name]).hexdigest()
        print(f"/* {name}.bin sha256: {digest} */")
    print()
    c_array("tnb_command", commands, "uint64_t", 16)
    for name in ADDRESS_REGISTERS:
        c_array(f"tnb_{name}", vectors[name], "uint8_t", 2)
    print("#endif")


def verify_equivalent(capture_paths):
    reference_path = capture_paths[0]
    reference = read_capture(reference_path)
    reference_task, reference_commands, reference_indices, _ = \
        normalized_commands(reference)

    for path in capture_paths[1:]:
        capture = read_capture(path)
        task, commands, indices, _ = normalized_commands(capture)
        if task[:8] != reference_task[:8]:
            raise ValueError(
                f"task metadata differs: {reference_path} != {path}")
        if commands != reference_commands or indices != reference_indices:
            raise ValueError(
                f"normalized command template differs: "
                f"{reference_path} != {path}")

    print(
        "equivalent command template: PASS "
        f"captures={len(capture_paths)} command_count={reference_task[6]}"
    )


def main():
    if len(sys.argv) == 8 and sys.argv[1] == "--emit-template":
        try:
            sizes = {
                "input": int(sys.argv[5], 0),
                "weight": int(sys.argv[6], 0),
                "output": int(sys.argv[7], 0),
            }
        except ValueError as error:
            raise SystemExit(f"invalid template size: {error}") from error
        if any(size <= 0 for size in sizes.values()):
            raise SystemExit("template sizes must be positive")
        emit_template(sys.argv[2], sys.argv[3], sys.argv[4], sizes)
        return

    if len(sys.argv) == 4 and sys.argv[1] == "--emit-c":
        emit_c(sys.argv[2], sys.argv[3])
        return

    if len(sys.argv) >= 4 and sys.argv[1] == "--verify-equivalent":
        verify_equivalent(sys.argv[2:])
        return

    if len(sys.argv) not in (2, 3):
        raise SystemExit(
            f"usage: {sys.argv[0]} CAPTURE [CAPTURE]\n"
            f"       {sys.argv[0]} --emit-template CAPTURE "
            "RELOCATED_CAPTURE NAME INPUT_SIZE WEIGHT_SIZE OUTPUT_SIZE\n"
            f"       {sys.argv[0]} --verify-equivalent CAPTURE "
            "CAPTURE [CAPTURE ...]\n"
            f"       {sys.argv[0]} --emit-c CAPTURE VECTOR_DIR"
        )

    first = read_capture(sys.argv[1])
    show(sys.argv[1], first)
    if len(sys.argv) == 2:
        return

    second = read_capture(sys.argv[2])
    show(sys.argv[2], second)
    for name in ("submit", "tasks", "gems", "task_object", "command_object"):
        diff = ranges(section(first, name), section(second, name))
        if not diff:
            print(f"{name}: identical")
        elif isinstance(diff[0], str):
            print(f"{name}: {diff[0]}")
        else:
            print(f"{name}: {len(diff)} changed ranges")
            for start, end in diff[:16]:
                print(f"  {start:#x}-{end:#x} ({end - start} bytes)")
    compare_commands(first, second)


if __name__ == "__main__":
    main()
