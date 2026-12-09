import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Minimal Node typing (avoids adding @types/node for two uses).
declare const process: {
  argv: string[];
  env: Record<string, string | undefined>;
};

function serverHostFromArgs(): string | undefined {
  const args = process.argv;
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg.startsWith('--server-host=')) {
      return arg.slice('--server-host='.length);
    }
    if (arg === '--server-host' && i + 1 < args.length) {
      return args[i + 1];
    }
  }
  return undefined;
}

// Accept `--server-host=<host>` (or `--server-host <host>`) as a command
// line parameter, e.g. `npm run dev -- -- --server-host=<pod>-80.proxy.runpod.net`.
// The extra `--` keeps Vite's own option parser happy (it rejects unknown
// flags, but ignores anything after `--`); the flag is still visible here in
// process.argv. A plain `VITE_SERVER_HOST=<host> npm run dev` works too, and
// the CLI flag takes precedence over the env var.
const serverHostFromCli = serverHostFromArgs();
if (serverHostFromCli) {
  process.env.VITE_SERVER_HOST = serverHostFromCli;
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
})
