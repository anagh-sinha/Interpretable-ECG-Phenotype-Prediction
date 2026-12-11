# Source this file (for example from ~/.bashrc). On a compute node where one of my jobs
# holds a GPU, it sets CUDA_VISIBLE_DEVICES to exactly that GPU. A plain SSH shell does not
# get the job environment and would otherwise see (and maybe use) every GPU on the node.
_gpu_attach() {
    case "$(hostname -s)" in
        scc[0-9]|scc[0-9][0-9]) return 0 ;;     # login nodes: nothing to do
    esac
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && return 0
    [ -n "${JOB_ID:-}" ] && return 0              # already inside a job shell
    local p v
    for p in $(pgrep -u "$USER"); do
        v=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -m1 '^CUDA_VISIBLE_DEVICES=')
        if [ -n "$v" ]; then
            export "$v"
            echo "[gpu] using GPU ${CUDA_VISIBLE_DEVICES} from my running job on $(hostname -s)"
            return 0
        fi
    done
}
_gpu_attach
unset -f _gpu_attach
