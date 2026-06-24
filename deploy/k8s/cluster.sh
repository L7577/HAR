#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────
# HAR K8s 本地集群管理脚本 (kind)
# 用法: ./cluster.sh {up|down|restart|status|wipe}
# ──────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CLUSTER_NAME="har-dev"
CLUSTER_CONFIG="$SCRIPT_DIR/kind/kind-cluster-config.yaml"
KUSTOMIZE_DIR="$SCRIPT_DIR/kind"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# ──────────────────────────────────────────────────────────
# 辅助函数
# ──────────────────────────────────────────────────────────
log_info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
log_ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }
banner()    { echo -e "\n${GREEN}═══ $* ═══${NC}"; }

# 检查 kind 和 kubectl 是否可用
check_prereqs() {
    local missing=()
    for cmd in kind kubectl; do
        if ! command -v "$cmd" &>/dev/null; then
            missing+=("$cmd")
        fi
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        log_error "缺少依赖: ${missing[*]}"
        log_info "安装 kind:  https://kind.sigs.k8s.io/docs/user/quick-start/#installation"
        log_info "安装 kubectl: https://kubernetes.io/docs/tasks/tools/"
        exit 1
    fi
}

# 集群是否运行中
is_running() {
    kind get clusters 2>/dev/null | grep -qx "$CLUSTER_NAME"
}

# ──────────────────────────────────────────────────────────
# up: 启动集群
# ──────────────────────────────────────────────────────────
cmd_up() {
    banner "启动 kind 集群: $CLUSTER_NAME"
    check_prereqs

    if is_running; then
        log_warn "集群 $CLUSTER_NAME 已在运行中"
        cmd_status
        return 0
    fi

    # 1. 创建集群
    log_info "创建集群 (1 control-plane + 3 workers)..."
    if [[ -f "$CLUSTER_CONFIG" ]]; then
        kind create cluster --name "$CLUSTER_NAME" --config "$CLUSTER_CONFIG"
    else
        log_error "找不到集群配置: $CLUSTER_CONFIG"
        exit 1
    fi
    log_ok "集群已创建"

    # 2. 切换 context
    kubectl config use-context "kind-$CLUSTER_NAME" &>/dev/null
    log_ok "kubectl context 已切换"

    # 3. 等待系统 Pods Ready
    log_info "等待系统 Pods (CoreDNS, kindnet)..."
    kubectl wait --for=condition=Ready pods --all -n kube-system --timeout=120s

    # 4. 应用 Kustomize
    banner "部署 HAR 应用"
    log_info "kubectl apply -k $KUSTOMIZE_DIR"
    kubectl apply -k "$KUSTOMIZE_DIR"

    # 5. 等待 HAR Pods Ready（celery 可能 CrashLoop，用独立超时）
    log_info "等待 HAR Pods（最多 120s，celery 健康问题单独处理）..."
    for deploy in backend frontend postgres redis; do
        if kubectl rollout status deployment/"$deploy" -n har --timeout=120s 2>/dev/null; then
            log_ok "$deploy: Ready"
        else
            log_warn "$deploy: 超时或不可用"
        fi
    done

    log_info "celery-worker 可能 CrashLoopBackOff（已知依赖问题），跳过等待"

    banner "集群就绪"
    cmd_status
    echo ""
    log_info "访问地址: http://127.0.0.1:8080"
    log_info "API 健康:  curl http://127.0.0.1:8080/api/health"
}

# ──────────────────────────────────────────────────────────
# down: 关闭集群（保留数据）
# ──────────────────────────────────────────────────────────
cmd_down() {
    banner "关闭 kind 集群: $CLUSTER_NAME"
    check_prereqs

    if ! is_running; then
        log_warn "集群 $CLUSTER_NAME 未运行"
        return 0
    fi

    # 显示当前资源状态
    echo ""
    kubectl get pods -n har -o wide 2>/dev/null || true
    echo ""

    # kind delete 会停止并删除容器；PVC 数据会丢失（kind 不做持久化）
    log_warn "kind 集群数据仅存活于容器生命周期，关闭后将丢失"
    read -rp "确认关闭集群 '$CLUSTER_NAME'? [y/N]: " confirm
    if [[ "$confirm" != "y" && "$confirm" != "Y" ]]; then
        log_info "已取消"
        return 0
    fi

    kind delete cluster --name "$CLUSTER_NAME"
    log_ok "集群 $CLUSTER_NAME 已关闭并删除"
}

# ──────────────────────────────────────────────────────────
# restart: 重启集群
# ──────────────────────────────────────────────────────────
cmd_restart() {
    cmd_down
    echo ""
    log_info "等待 3 秒后启动..."
    sleep 3
    cmd_up
}

# ──────────────────────────────────────────────────────────
# status: 查看集群状态
# ──────────────────────────────────────────────────────────
cmd_status() {
    banner "集群状态"

    if ! is_running; then
        log_warn "集群 $CLUSTER_NAME 未运行"
        echo ""
        log_info "启动: $0 up"
        return 0
    fi

    # 节点
    echo -e "\n${CYAN}── 节点 ──${NC}"
    kubectl get nodes -o wide 2>/dev/null

    # Pods
    echo -e "\n${CYAN}── Pods (har namespace) ──${NC}"
    kubectl get pods -n har -o wide 2>/dev/null

    # 系统 Pods
    echo -e "\n${CYAN}── 系统 Pods ──${NC}"
    kubectl get pods -n kube-system 2>/dev/null

    # 端口映射
    echo -e "\n${CYAN}── 端口映射 ──${NC}"
    docker ps --filter "name=$CLUSTER_NAME" --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' 2>/dev/null
}

# ──────────────────────────────────────────────────────────
# wipe: 彻底清除（delete + prune dangling images）
# ──────────────────────────────────────────────────────────
cmd_wipe() {
    banner "彻底清除集群及残留"
    check_prereqs

    if is_running; then
        log_info "删除集群 $CLUSTER_NAME..."
        kind delete cluster --name "$CLUSTER_NAME"
    else
        log_warn "集群 $CLUSTER_NAME 未运行"
    fi

    log_info "清理 dangling 镜像..."
    docker image prune -f

    log_ok "清除完成"
}

# ──────────────────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────────────────
usage() {
    echo "用法: $0 {up|down|restart|status|wipe}"
    echo ""
    echo "  up      创建 kind 集群并部署 HAR 应用"
    echo "  down    安全关闭集群（需确认）"
    echo "  restart 关闭后重新启动"
    echo "  status  查看节点/Pod/端口状态"
    echo "  wipe    彻底删除集群并清理残留镜像"
    exit 1
}

case "${1:-}" in
    up)      cmd_up ;;
    down)    cmd_down ;;
    restart) cmd_restart ;;
    status)  cmd_status ;;
    wipe)    cmd_wipe ;;
    *)       usage ;;
esac
