import fs from 'node:fs/promises';
import path from 'node:path';

export interface UdsSocketSecurityOptions {
  /**
   * Explicitly permit Kubernetes `securityContext.fsGroup` group-owned directories/sockets
   * (`2770`/`0770` dir or `0660` socket): still enforces non-symlink, zero world bits (`(mode & 0o007) === 0`),
   * and `uid === getuid() || getgid() === gid || getgroups().includes(gid)`.
   */
  readonly allowFsgroupDir?: boolean;
}

function isEnoentError(err: unknown): boolean {
  return (
    typeof err === 'object' &&
    err !== null &&
    'code' in err &&
    (err as { code?: unknown }).code === 'ENOENT'
  );
}

function isOwnedByCurrentUidOrFsgroup(
  st: { readonly uid: number; readonly gid: number },
  allowFsgroupDir: boolean,
): boolean {
  if (typeof process.getuid !== 'function') {
    return true;
  }
  if (st.uid === process.getuid()) {
    return true;
  }
  if (!allowFsgroupDir) {
    return false;
  }
  if (typeof process.getgid === 'function' && process.getgid() === st.gid) {
    return true;
  }
  if (typeof process.getgroups === 'function' && process.getgroups().includes(st.gid)) {
    return true;
  }
  return false;
}

/**
 * Ensures the parent directory for a UNIX domain socket exists, is a real directory
 * (never a symlink), is owned by the current UID (or active `fsGroup` when `allowFsgroupDir` is enabled),
 * and grants zero world permissions (e.g. `0700`/`0750`, or `0770`/`2770` under `allowFsgroupDir`).
 */
export async function ensurePrivateSocketDirectory(
  socketPath: string,
  options?: UdsSocketSecurityOptions,
): Promise<void> {
  const allowFsgroupDir = options?.allowFsgroupDir === true;
  const dir = path.dirname(socketPath);
  await fs.mkdir(dir, { recursive: true, mode: allowFsgroupDir ? 0o770 : 0o700 });
  const st = await fs.lstat(dir);
  if (st.isSymbolicLink() || !st.isDirectory()) {
    throw new Error(
      `Refusing unsafe UDS parent directory "${dir}": expected a real directory (not a symlink).`,
    );
  }
  if (!isOwnedByCurrentUidOrFsgroup(st, allowFsgroupDir)) {
    throw new Error(
      `Refusing unsafe UDS parent directory "${dir}": owned by uid ${st.uid} gid ${st.gid}, expected uid ${process.getuid?.() ?? 'current'}${allowFsgroupDir ? ' or active fsGroup gid' : ''}.`,
    );
  }
  if (allowFsgroupDir) {
    if ((st.mode & 0o007) !== 0) {
      throw new Error(
        `Refusing unsafe UDS parent directory "${dir}": mode ${(st.mode & 0o7777).toString(8)} permits world access; require zero world bits (e.g. 0770 or 2770).`,
      );
    }
  } else if ((st.mode & 0o027) !== 0) {
    const reason =
      (st.mode & 0o007) !== 0 ? 'permits world access' : 'permits group write access';
    throw new Error(
      `Refusing unsafe UDS parent directory "${dir}": mode ${(st.mode & 0o777).toString(8)} ${reason}; require private 0700 or 0750 directory.`,
    );
  }
}

/**
 * Unlinks an existing UDS path ONLY if `lstat()` confirms it is a real POSIX socket
 * owned by the current user (or active `fsGroup` when `allowFsgroupDir` is enabled),
 * refusing symlinks, regular files, directories, and FIFOs.
 */
export async function safeUnlinkSocket(
  socketPath: string,
  options?: UdsSocketSecurityOptions,
): Promise<void> {
  const allowFsgroupDir = options?.allowFsgroupDir === true;
  let st: Awaited<ReturnType<typeof fs.lstat>>;
  try {
    st = await fs.lstat(socketPath);
  } catch (err) {
    if (isEnoentError(err)) {
      return;
    }
    throw err;
  }
  if (st.isSymbolicLink() || !st.isSocket()) {
    throw new Error(
      `Refusing to unlink non-socket path "${socketPath}": only real UNIX domain sockets may be unlinked.`,
    );
  }
  if (!isOwnedByCurrentUidOrFsgroup(st, allowFsgroupDir)) {
    throw new Error(
      `Refusing to unlink UDS "${socketPath}": owned by uid ${st.uid} gid ${st.gid}, expected uid ${process.getuid?.() ?? 'current'}${allowFsgroupDir ? ' or active fsGroup gid' : ''}.`,
    );
  }
  try {
    await fs.unlink(socketPath);
  } catch (err) {
    if (!isEnoentError(err)) {
      throw err;
    }
  }
}

/**
 * Applies POSIX mode (`0660` by default) to a UDS path ONLY if `lstat()` confirms
 * it is a real UNIX domain socket owned by the current user (or active `fsGroup` when `allowFsgroupDir` is enabled),
 * blocking symlink chmod attacks.
 */
export async function safeChmodSocket(
  socketPath: string,
  mode = 0o660,
  options?: UdsSocketSecurityOptions,
): Promise<void> {
  const allowFsgroupDir = options?.allowFsgroupDir === true;
  const st = await fs.lstat(socketPath);
  if (st.isSymbolicLink() || !st.isSocket()) {
    throw new Error(
      `Refusing to chmod non-socket path "${socketPath}": target must be a real UNIX domain socket (not a symlink or regular file).`,
    );
  }
  if (!isOwnedByCurrentUidOrFsgroup(st, allowFsgroupDir)) {
    throw new Error(
      `Refusing to chmod UDS "${socketPath}": owned by uid ${st.uid} gid ${st.gid}, expected uid ${process.getuid?.() ?? 'current'}${allowFsgroupDir ? ' or active fsGroup gid' : ''}.`,
    );
  }
  if ((mode & 0o007) !== 0) {
    throw new Error(
      `Refusing to chmod UDS "${socketPath}" to world-accessible mode ${mode.toString(8)}.`,
    );
  }
  await fs.chmod(socketPath, mode);
}
