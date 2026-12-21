import type { KernelCfgBlock, KernelCfgEdge } from '../types';

export interface AnnotatedHtrLine {
  lineNo: number;
  raw: string;
  opcode: string;
  glossEn: string;
  glossZh: string;
  isControl: boolean;
  isComm: boolean;
}

export interface HtrFlowStage {
  id: string;
  blockId: string;
  label: string;
  titleEn: string;
  titleZh: string;
  summaryEn: string;
  summaryZh: string;
  role: string;
  htrLines: AnnotatedHtrLine[];
  instCount: number;
  execCount: number;
  cycleSharePct: number;
  inPrimaryLoop: boolean;
  isLoopHeader: boolean;
  isLoopLatch: boolean;
  loopKind?: string;
  loopTrip?: number;
}

export function glossHtrLine(rawLine: string): {
  opcode: string;
  glossEn: string;
  glossZh: string;
  isControl: boolean;
  isComm: boolean;
} {
  const line = rawLine.trim();
  if (!line || line.startsWith('#')) {
    return { opcode: '#', glossEn: 'Comment / metadata', glossZh: '注释 / 元信息', isControl: false, isComm: false };
  }
  const parts = line.split(/\s+/);
  const op = parts[0].toUpperCase();
  const hasPeer = /\bpeer=/.test(line) || /\bcomm=/.test(line) || /\bNIC\b/i.test(line);

  if (op === 'WG' || op === 'WAVE' || op === 'KERNEL') {
    return {
      opcode: op,
      glossEn: 'Launch geometry / wavefront header',
      glossZh: '线程组 / Wavefront 启动配置头',
      isControl: true,
      isComm: false,
    };
  }
  if (op === 'LABEL') {
    return {
      opcode: 'LABEL',
      glossEn: `Jump target ${parts[1] ?? ''}`,
      glossZh: `基本块入口标签 ${parts[1] ?? ''}`,
      isControl: true,
      isComm: false,
    };
  }
  if (op === 'CBR') {
    const tripMatch = line.match(/trip=(\d+)/);
    const probMatch = line.match(/prob=([\d.]+)/);
    const target = parts[1] ?? '';
    if (tripMatch) {
      const trip = Number(tripMatch[1]);
      return {
        opcode: 'CBR',
        glossEn: `Loop back to ${target} (${trip} iterations)`,
        glossZh: `循环跳回 ${target}（执行 ${trip} 次）`,
        isControl: true,
        isComm: false,
      };
    }
    if (probMatch) {
      return {
        opcode: 'CBR',
        glossEn: `Conditional branch to ${target} (p=${probMatch[1]})`,
        glossZh: `条件分支跳转到 ${target}（概率 ${probMatch[1]}）`,
        isControl: true,
        isComm: false,
      };
    }
    return {
      opcode: 'CBR',
      glossEn: `Conditional branch to ${target}`,
      glossZh: `条件跳转到 ${target}`,
      isControl: true,
      isComm: false,
    };
  }
  if (op === 'BR') {
    return {
      opcode: 'BR',
      glossEn: `Unconditional jump to ${parts[1] ?? ''}`,
      glossZh: `无条件跳转到 ${parts[1] ?? ''}`,
      isControl: true,
      isComm: false,
    };
  }
  if (op === 'END' || op === 'EXIT') {
    return {
      opcode: op,
      glossEn: 'End wavefront execution',
      glossZh: '结束当前 Wavefront 执行',
      isControl: true,
      isComm: false,
    };
  }
  if (op === 'MFMA' || op === 'WMMA') {
    return {
      opcode: op,
      glossEn: 'Matrix Fused Multiply-Add on Matrix Core',
      glossZh: '矩阵核心 (MFMA) 乘加计算',
      isControl: false,
      isComm: false,
    };
  }
  if (op === 'ST' || op === 'ST_PEER' || op === 'PUT') {
    return {
      opcode: op,
      glossEn: hasPeer ? 'Remote GPU / fabric write (Put payload)' : 'Write tensor tile to HBM/L2',
      glossZh: hasPeer ? '跨卡远端写入（发送通信负载）' : '将计算结果写回显存/L2',
      isControl: false,
      isComm: hasPeer,
    };
  }
  if (op === 'LD' || op === 'LD_PEER' || op === 'GET') {
    return {
      opcode: op,
      glossEn: hasPeer ? 'Remote GPU / fabric read (Get payload)' : 'Load data from HBM/L2 into VGPRs',
      glossZh: hasPeer ? '跨卡远端读取（拉取通信负载）' : '从显存/L2 读取数据到向量寄存器',
      isControl: false,
      isComm: hasPeer,
    };
  }
  if (op === 'ATOMIC') {
    return {
      opcode: 'ATOMIC',
      glossEn: 'Atomic signal / flag synchronization across ranks or CUs',
      glossZh: '原子信号/标志位同步（跨卡或跨 CU 协调）',
      isControl: false,
      isComm: true,
    };
  }
  if (op === 'LDS' || op === 'DS_READ' || op === 'DS_WRITE') {
    return {
      opcode: op,
      glossEn: 'On-chip LDS shared memory staging',
      glossZh: '片上共享内存 (LDS) 数据搬运/复用',
      isControl: false,
      isComm: false,
    };
  }
  if (op === 'WAITCNT' || op === 'WAIT' || op === 'FENCE') {
    return {
      opcode: op,
      glossEn: 'Wait for in-flight memory / fabric ops to complete',
      glossZh: '等待未完成的访存或跨卡通信事务落盘',
      isControl: false,
      isComm: hasPeer,
    };
  }
  if (op === 'BARRIER') {
    return {
      opcode: 'BARRIER',
      glossEn: 'Workgroup barrier — synchronize all waves in CTA',
      glossZh: '线程组栅栏 — 同步 CTA 内所有 Wavefront',
      isControl: true,
      isComm: false,
    };
  }
  if (op === 'SALU' || op === 'S_ALU') {
    return {
      opcode: op,
      glossEn: 'Scalar address / loop counter arithmetic',
      glossZh: '标量地址计算与循环计数更新',
      isControl: false,
      isComm: false,
    };
  }
  if (op === 'ALU' || op === 'VALU') {
    return {
      opcode: op,
      glossEn: 'Vector ALU compute / address offset / activation',
      glossZh: '向量 ALU 运算 / 地址偏移 / 激活函数',
      isControl: false,
      isComm: false,
    };
  }
  if (op === 'ASYNC') {
    return {
      opcode: op,
      glossEn: 'Async global-to-LDS DMA copy',
      glossZh: '异步显存到 LDS 直接搬运',
      isControl: false,
      isComm: false,
    };
  }
  return {
    opcode: op,
    glossEn: 'Microarch trace instruction',
    glossZh: '指令级微架构 Trace 操作',
    isControl: false,
    isComm: hasPeer,
  };
}

export function glossIrOp(opName: string, group: string): { en: string; zh: string } {
  const up = (opName || '').toUpperCase();
  if (group === 'MFMA' || up.includes('MFMA')) return { en: 'Matrix Core multiply-accumulate', zh: '矩阵核心乘加' };
  if (up.includes('ATOMIC')) return { en: 'Atomic sync / flag update', zh: '原子同步/信号更新' };
  if (up === 'ST' || up.includes('STORE')) return { en: 'Memory / peer store', zh: '显存/远端写入' };
  if (up === 'LD' || up.includes('LOAD')) return { en: 'Memory / peer load', zh: '显存/远端读取' };
  if (group === 'LDS' || up.includes('LDS')) return { en: 'Shared memory (LDS) access', zh: 'LDS 共享内存读写' };
  if (up.includes('WAIT')) return { en: 'Wait for memory ops', zh: '等待访存完成' };
  if (up.includes('BARRIER')) return { en: 'Workgroup barrier sync', zh: '线程组同步栅栏' };
  if (up === 'CBR') return { en: 'Conditional branch / loop', zh: '条件分支/循环' };
  if (up === 'BR') return { en: 'Unconditional jump', zh: '无条件跳转' };
  if (up === 'END' || up === 'EXIT') return { en: 'Kernel exit', zh: '退出核函数' };
  if (group === 'SALU') return { en: 'Scalar addr / counter', zh: '标量地址/计数' };
  if (group === 'ALU') return { en: 'Vector ALU / offset', zh: '向量计算/偏移' };
  return { en: group, zh: group };
}

/**
 * Partition HTR preview lines by CFG block LABEL markers so clicking any node
 * in the HTR Flow diagram shows its exact .htr instructions with plain-language glosses.
 */
export function mapHtrLinesByBlock(
  htrLines: readonly string[],
  blocks: readonly KernelCfgBlock[],
): { headerLines: AnnotatedHtrLine[]; byBlockId: Map<string, AnnotatedHtrLine[]> } {
  const labelToBlockId = new Map<string, string>();
  for (const b of blocks) {
    labelToBlockId.set(b.label, b.id);
    for (const alias of b.aliases ?? []) {
      labelToBlockId.set(alias, b.id);
    }
  }

  const headerLines: AnnotatedHtrLine[] = [];
  const byBlockId = new Map<string, AnnotatedHtrLine[]>();
  let currentBlockId: string | null = null;

  htrLines.forEach((raw, idx) => {
    const trimmed = raw.trim();
    if (!trimmed) return;
    const g = glossHtrLine(trimmed);
    const annotated: AnnotatedHtrLine = {
      lineNo: idx + 1,
      raw,
      ...g,
    };

    if (trimmed.startsWith('LABEL ')) {
      const lbl = trimmed.split(/\s+/)[1] ?? '';
      const matched = labelToBlockId.get(lbl);
      if (matched) {
        currentBlockId = matched;
      }
    }

    if (!currentBlockId) {
      headerLines.push(annotated);
    } else {
      const list = byBlockId.get(currentBlockId) ?? [];
      list.push(annotated);
      byBlockId.set(currentBlockId, list);
    }
  });

  // If the HTR trace had no LABEL markers (linear kernel), attach body to entry block
  if (byBlockId.size === 0 && blocks.length > 0) {
    const nonHeader = headerLines.filter((l) => l.opcode !== 'WG' && l.opcode !== 'WAVE' && l.opcode !== '#');
    if (nonHeader.length > 0) {
      byBlockId.set(blocks[0].id, nonHeader);
    }
  }

  return { headerLines, byBlockId };
}

export function fallbackBlockSemantics(block: KernelCfgBlock): {
  role: string;
  titleEn: string;
  titleZh: string;
  summaryEn: string;
  summaryZh: string;
} {
  if (block.semantic_title && block.semantic_title_zh) {
    return {
      role: block.semantic_role || 'compute',
      titleEn: block.semantic_title,
      titleZh: block.semantic_title_zh,
      summaryEn: block.semantic_summary || block.semantic_title,
      summaryZh: block.semantic_summary_zh || block.semantic_title_zh,
    };
  }
  const m = block.inst_mix;
  if (block.is_entry) {
    return {
      role: 'prologue',
      titleEn: 'Kernel Entry & Arg Setup',
      titleZh: '入口参数与地址初始化',
      summaryEn: 'Reads kernel arguments and computes initial thread/tile offsets.',
      summaryZh: '读取核函数启动参数并计算初始线程与数据偏移。',
    };
  }
  if (block.is_exit) {
    return {
      role: 'epilogue',
      titleEn: 'Writeback & Exit',
      titleZh: '写回结果并退出',
      summaryEn: 'Stores final results and terminates the wavefront.',
      summaryZh: '写回最终结果并结束 Wavefront 执行。',
    };
  }
  if (m.MFMA > 0) {
    return {
      role: 'compute_mfma',
      titleEn: 'Matrix Core (MFMA) Compute',
      titleZh: 'MFMA 矩阵核心计算',
      summaryEn: `Executes ${m.MFMA} MFMA matrix ops with memory/LDS staging.`,
      summaryZh: `执行 ${m.MFMA} 条 MFMA 矩阵核心指令，配合显存/LDS 流水线计算。`,
    };
  }
  if (m.LDS > 0 && m.LDS >= m.VMEM) {
    return {
      role: 'lds_stage',
      titleEn: 'LDS Shared Memory Staging',
      titleZh: 'LDS 共享内存搬运',
      summaryEn: `Stages tiles through on-chip LDS (${m.LDS} LDS ops).`,
      summaryZh: `通过片上 LDS 共享内存暂存和复用数据块（${m.LDS} 条 LDS 指令）。`,
    };
  }
  if (m.VMEM > 0) {
    return {
      role: 'mem_load',
      titleEn: 'Memory Load / Prefetch',
      titleZh: '显存读取与预取',
      summaryEn: `Issues ${m.VMEM} vector memory ops to fetch or store data.`,
      summaryZh: `发起 ${m.VMEM} 条向量访存指令读取或写回数据。`,
    };
  }
  return {
    role: 'branch_ctrl',
    titleEn: 'Control & Address Math',
    titleZh: '控制流与地址计算',
    summaryEn: 'Updates scalar counters, pointer offsets, and evaluates branch guards.',
    summaryZh: '更新标量循环计数器、地址偏移并判断条件分支。',
  };
}

export function getLoopKindBadge(
  edge: KernelCfgEdge,
  isZh: boolean,
): { label: string; stroke: string; textColor: string; dash?: string; markerId: string } {
  const lk = edge.loop_kind;
  if (lk === 'spin_wait') {
    return {
      label: isZh ? `轮询折叠 ×${edge.trip || 1}` : `spin-wait ×${edge.trip || 1}`,
      stroke: '#d97706',
      textColor: '#b45309',
      dash: '4 3',
      markerId: 'cfg-arrow-amber',
    };
  }
  if (lk === 'aux_loop') {
    return {
      label: isZh ? `辅助循环 ×${edge.trip || 1}` : `aux ×${edge.trip || 1}`,
      stroke: '#64748b',
      textColor: '#475569',
      dash: '5 3',
      markerId: 'cfg-arrow-slate',
    };
  }
  if (lk === 'comm_payload') {
    return {
      label: isZh ? `通信主循环 ×${edge.trip}` : `payload ×${edge.trip}`,
      stroke: '#be123c',
      textColor: '#9f1239',
      markerId: 'cfg-arrow-rose',
    };
  }
  if (lk === 'primary_compute') {
    return {
      label: isZh ? `计算主循环 ×${edge.trip}` : `K-loop ×${edge.trip}`,
      stroke: '#be123c',
      textColor: '#9f1239',
      markerId: 'cfg-arrow-rose',
    };
  }
  return {
    label: edge.label || (edge.trip ? `×${edge.trip}` : 'loop'),
    stroke: '#be123c',
    textColor: '#9f1239',
    markerId: 'cfg-arrow-rose',
  };
}
