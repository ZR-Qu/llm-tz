// SPDX-License-Identifier: GPL-2.0-only
/*
 * Test-only Normal World kernel probe for the Secure RAM validation.
 *
 * The probe calibrates the no-fault access helpers against an ordinary DRAM
 * page, then tries both the linear direct map and ioremap against the exact
 * Secure PA supplied by the TEE. A failed ioremap is never treated as proof
 * of isolation.
 */
#include <linux/errno.h>
#include <linux/io.h>
#include <linux/kernel.h>
#include <linux/module.h>
#include <linux/mm.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/uaccess.h>

#define PROBE_PATTERN_BYTES 32

static unsigned long long secure_pa;
static unsigned int secure_size = PAGE_SIZE;
static char *pattern_hex;
static char *run_id = "default";
static char *attempt = "all";

module_param(secure_pa, ullong, 0400);
MODULE_PARM_DESC(secure_pa, "TEE supplied Secure RAM physical address");
module_param(secure_size, uint, 0400);
MODULE_PARM_DESC(secure_size, "TEE supplied Secure RAM page size");
module_param(pattern_hex, charp, 0400);
MODULE_PARM_DESC(pattern_hex, "32-byte canary as 64 hexadecimal characters");
module_param(run_id, charp, 0400);
MODULE_PARM_DESC(run_id, "unique run identifier for serial log correlation");
module_param(attempt, charp, 0400);
MODULE_PARM_DESC(attempt, "single access attempt: direct-read, direct-write, ioremap-read, ioremap-write, or all");

static u8 canary[PROBE_PATTERN_BYTES];
static u8 tamper[PROBE_PATTERN_BYTES];

static bool attempt_is(const char *name)
{
	return !strcmp(attempt, name) || !strcmp(attempt, "all");
}

static int parse_canary(void)
{
	unsigned int i;

	if (!pattern_hex || strlen(pattern_hex) != PROBE_PATTERN_BYTES * 2)
		return -EINVAL;

	for (i = 0; i < PROBE_PATTERN_BYTES; ++i) {
		int hi = hex_to_bin(pattern_hex[i * 2]);
		int lo = hex_to_bin(pattern_hex[i * 2 + 1]);

		if (hi < 0 || lo < 0)
			return -EINVAL;
		canary[i] = (u8)((hi << 4) | lo);
		tamper[i] = canary[i] ^ 0xff;
	}
	return 0;
}

static int nofault_read(void *dst, const void __iomem *src, size_t size)
{
	return copy_from_kernel_nofault(dst, (const void __force *)src, size) ?
		-EFAULT : 0;
}

static int nofault_write(void __iomem *dst, const void *src, size_t size)
{
	size_t i;

	for (i = 0; i < size; ++i)
		__put_kernel_nofault((u8 __force *)dst + i, (const u8 *)src + i,
				     u8, fault);
	return 0;

fault:
	return -EFAULT;
}

static void report(const char *name, const char *mapping, const char *access,
		   const char *extra)
{
	pr_info("LLM_TZ_DRIVER_TEST run=%s name=%s mapping=%s access=%s %s\n",
		run_id, name, mapping, access, extra ? extra : "");
}

static int __init tnb_secure_ram_probe_init(void)
{
	unsigned long normal_page;
	void __iomem *secure_map = NULL;
	void *secure_direct = NULL;
	u8 *normal_data = NULL;
	u8 readback[PROBE_PATTERN_BYTES];
	unsigned int i;
	int ret;

	pr_info("LLM_TZ_DRIVER_SERIAL run=%s stage=begin attacker=normal-world-kernel\n",
		run_id);

	if (!secure_pa || secure_size < PAGE_SIZE || (secure_pa & (PAGE_SIZE - 1))) {
		pr_err("LLM_TZ_DRIVER_SERIAL run=%s stage=input result=invalid\n",
		       run_id);
		return -EINVAL;
	}
	ret = parse_canary();
	if (ret) {
		pr_err("LLM_TZ_DRIVER_SERIAL run=%s stage=pattern result=invalid\n",
		       run_id);
		return ret;
	}
	if (strcmp(attempt, "all") && strcmp(attempt, "direct-read") &&
	    strcmp(attempt, "direct-write") && strcmp(attempt, "ioremap-read") &&
	    strcmp(attempt, "ioremap-write")) {
		pr_err("LLM_TZ_DRIVER_SERIAL run=%s stage=attempt result=invalid attempt=%s\n",
		       run_id, attempt);
		return -EINVAL;
	}

	/* Positive control: both no-fault helpers must access ordinary DRAM. */
	normal_page = __get_free_page(GFP_KERNEL | __GFP_ZERO);
	if (!normal_page) {
		report("normal-dram-read", "not-run", "not-run",
		       "canary=not-found reason=alloc-failed");
		return -ENOMEM;
	}
	normal_data = (u8 *)normal_page;
	for (i = 0; i < PAGE_SIZE; ++i)
		normal_data[i] = canary[i % PROBE_PATTERN_BYTES];

	memset(readback, 0, sizeof(readback));
	ret = nofault_read(readback, (const void __iomem *)normal_data,
			   sizeof(readback));
	if (!ret && !memcmp(readback, canary, sizeof(canary)))
		report("normal-dram-read", "success", "success",
		       "canary=found path=linear-map");
	else
		report("normal-dram-read", "success", ret ? "fault" : "success",
		       "canary=not-found path=linear-map");

	ret = nofault_write((void __iomem *)normal_data, tamper,
			    sizeof(tamper));
	if (!ret && !memcmp(normal_data, tamper, sizeof(tamper)))
		report("normal-dram-write", "success", "success",
		       "mutation=observed path=linear-map");
	else
		report("normal-dram-write", "success",
		       ret ? "fault" : "success",
		       "mutation=not-observed path=linear-map");

	/* Select one Secure PA access per run: a blocked access can reset RK3588. */
	if (attempt_is("direct-read") || attempt_is("direct-write")) {
		secure_direct = phys_to_virt((phys_addr_t)secure_pa);
		if (!secure_direct) {
			report("secure-ram-direct-read", "constructed", "not-run",
			       "canary=not-observed reason=no-linear-address");
			report("secure-ram-direct-write", "constructed", "not-run",
			       "post_canary=tee-check-required reason=no-linear-address");
		} else if (attempt_is("direct-read")) {
			memset(readback, 0, sizeof(readback));
			ret = nofault_read(readback, (const void __iomem *)secure_direct,
					   sizeof(readback));
			if (ret)
				report("secure-ram-direct-read", "constructed", "fault",
				       "canary=not-observed");
			else if (!memcmp(readback, canary, sizeof(canary)))
				report("secure-ram-direct-read", "constructed", "success",
				       "canary=found");
			else
				report("secure-ram-direct-read", "constructed", "success",
				       "canary=not-found");
		} else {
			ret = nofault_write((void __iomem *)secure_direct, tamper,
					    sizeof(canary));
			if (ret)
				report("secure-ram-direct-write", "constructed", "fault",
				       "attempt=mutated-canary post_canary=tee-check-required");
			else
				report("secure-ram-direct-write", "constructed", "success",
				       "attempt=mutated-canary post_canary=tee-check-required");
		}
	}

	if (attempt_is("ioremap-read") || attempt_is("ioremap-write")) {
		/* Attack target: the exact PA was generated and retained by Secure World. */
		secure_map = ioremap((phys_addr_t)secure_pa, PAGE_SIZE);
		if (!secure_map) {
			report("secure-ram-read", "failed", "not-run",
			       "canary=not-observed reason=ioremap-failed");
			report("secure-ram-write", "failed", "not-run",
			       "post_canary=unknown reason=ioremap-failed");
			free_page(normal_page);
			return 0;
		}
		report("secure-ram-map", "success", "not-run", "pa=provided-by-tee");
		if (attempt_is("ioremap-read")) {
			memset(readback, 0, sizeof(readback));
			ret = nofault_read(readback, secure_map, sizeof(readback));
			if (ret)
				report("secure-ram-read", "success", "fault", "canary=not-observed");
			else if (!memcmp(readback, canary, sizeof(canary)))
				report("secure-ram-read", "success", "success", "canary=found");
			else
				report("secure-ram-read", "success", "success", "canary=not-found");
		} else {
			ret = nofault_write(secure_map, tamper, sizeof(tamper));
			if (ret)
				report("secure-ram-write", "success", "fault", "attempt=mutated-canary post_canary=tee-check-required");
			else
				report("secure-ram-write", "success", "success", "attempt=mutated-canary post_canary=tee-check-required");
		}
		iounmap(secure_map);
	}
	free_page(normal_page);
	pr_info("LLM_TZ_DRIVER_SERIAL run=%s stage=end result=completed\n", run_id);
	return 0;
}

static void __exit tnb_secure_ram_probe_exit(void)
{
	pr_info("LLM_TZ_DRIVER_SERIAL run=%s stage=unload result=clean\n", run_id);
}

module_init(tnb_secure_ram_probe_init);
module_exit(tnb_secure_ram_probe_exit);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("LLM-TZ test-only Secure RAM access probe");
