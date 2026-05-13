"""
Setup e treino local com nnU-Net (GPU ou CPU).

Execute este script uma vez para configurar o ambiente.
Depois use os comandos nnU-Net diretamente no terminal.

Uso:
    python treinar_local.py --setup --cuda cu121         # instala PyTorch CUDA + nnU-Net
    python treinar_local.py --check-cuda                 # verifica dispositivo (GPU ou CPU)
    python treinar_local.py --preprocess                 # roda apenas plan_and_preprocess
    python treinar_local.py --treinar                    # roda preprocess + treino (padrão)
    python treinar_local.py --treinar --skip-preprocess  # roda apenas treino (sem preprocess)
    python treinar_local.py --avaliar                    # avalia os resultados

NOTAS IMPORTANTES:
- Se tiver GPU: treinamento sera RAPIDO
- Se tiver apenas CPU: treinamento sera MUITO LENTO (dias), mas vai funcionar
- Use --np 1 para CPU para evitar problemas de memoria
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
SCRIPT_DIR          = Path(__file__).parent.resolve()   # src/treinamento/
PROJECT_ROOT        = SCRIPT_DIR.parent.parent           # modelo_ia/
DATA_DIR            = PROJECT_ROOT / "data"
NNUNET_RAW_DIR      = DATA_DIR / "nnunet"
NNUNET_PREPROC_DIR  = DATA_DIR / "nnunet_preprocessed"
RESULTS_DIR         = PROJECT_ROOT / "modelo_treinado"
DATASET_ID          = "001"


def definir_env() -> dict:
    """Retorna as variáveis de ambiente necessárias para o nnU-Net.
    
    Se CUDA não estiver disponível, força PyTorch a usar CPU.
    """
    env = {
        **os.environ,
        "nnUNet_raw":          str(NNUNET_RAW_DIR),
        "nnUNet_preprocessed": str(NNUNET_PREPROC_DIR),
        "nnUNet_results":      str(RESULTS_DIR),
        "OMP_NUM_THREADS":     "8",
        "MKL_NUM_THREADS":     "8",
    }
    
    # Detecta se CUDA está disponível
    cuda_check = subprocess.run([sys.executable, "-c", 
                                 "import torch; print(1 if torch.cuda.is_available() else 0)"],
                                capture_output=True, text=True)
    
    if cuda_check.returncode != 0 or "1" not in cuda_check.stdout:
        # CUDA não disponível - força PyTorch a usar CPU
        env["CUDA_VISIBLE_DEVICES"] = ""
    
    return env


def detectar_num_cores(manual_np: int | None = None) -> int:
    """Detecta número de cores disponíveis e retorna valor seguro para -np.
    
    Args:
        manual_np: Se fornecido, usa este valor em vez de detectar automaticamente.
    """
    if manual_np is not None:
        print(f"   Usando -np={manual_np} (manual)")
        return manual_np
    
    num_cores = os.cpu_count() or 1
    
    # Detecta se GPU está disponível
    cuda_check = subprocess.run([sys.executable, "-c", 
                                 "import torch; print('1' if torch.cuda.is_available() else '0')"],
                                capture_output=True, text=True)
    usando_gpu = cuda_check.returncode == 0 and "1" in cuda_check.stdout
    
    if usando_gpu:
        # Com GPU: usa 70% dos cores para evitar sobrecarga
        num_processos = max(1, int(num_cores * 0.7))
    else:
        # Sem GPU (CPU apenas): usa 50% dos cores para evitar problemas de memoria
        num_processos = max(1, int(num_cores * 0.5))
    
    print(f"   Cores disponiveis: {num_cores} -> usando {num_processos} para pre-processamento")
    return num_processos


def run(cmd: list[str], env: dict | None = None) -> int:
    """Executa um comando e retorna o exit code."""
    print(f"\n▶  {' '.join(str(c) for c in cmd)}\n")
    result = subprocess.run(cmd, env=env or definir_env())
    return result.returncode


def cmd_setup(cuda_version: str | None = None):
    """Instala PyTorch com CUDA e nnU-Net.
    
    Args:
        cuda_version: Versão CUDA a usar ('cu118', 'cu121', 'cpu'). 
                     Se None, tenta detectar automaticamente.
    
    IMPORTANTE: Mesmo sem GPU física, instale PyTorch com suporte CUDA para 
    evitar erro "Torch not compiled with CUDA enabled" no nnUNet.
    """
    print("=" * 60)
    print("Setup: instalando dependencias")
    print("=" * 60)
    print("")
    print("IMPORTANTE: Instalando PyTorch com suporte CUDA")
    print("(Mesmo que voce nao tenha GPU, PyTorch precisa ser compilado com CUDA)")
    print("")

    # Detecta versão CUDA disponível
    if cuda_version is None:
        try:
            nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=5)
            if nvcc.returncode == 0:
                if "release 11" in nvcc.stdout:
                    cuda_version = "cu118"
                elif "release 12" in nvcc.stdout:
                    cuda_version = "cu121"
                else:
                    cuda_version = "cu121"  # padrao
            else:
                cuda_version = "cu121"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            # Se nvcc não foi encontrado, assume CUDA 12.1
            cuda_version = "cu121"

    print(f"   Usando PyTorch com {cuda_version}")
    
    # Se foi detectado como cpu, avisa
    if cuda_version == "cpu":
        print("   ⚠️  AVISO: PyTorch será instalado para CPU apenas!")
        print("   Se você tem GPU, instale CUDA SDK e rode novamente com --cuda cu121")
    
    torch_url = f"https://download.pytorch.org/whl/{cuda_version}"
    code = run([sys.executable, "-m", "pip", "install", "--upgrade",
         "torch", "torchvision",
         "--index-url", torch_url])
    
    if code != 0:
        print("❌ Erro ao instalar PyTorch")
        return code

    code = run([sys.executable, "-m", "pip", "install", "nnunetv2"])
    
    if code != 0:
        print("❌ Erro ao instalar nnunetv2")
        return code

    # Verificação
    code = run([sys.executable, "-c",
        "import torch; "
        "print(f'PyTorch {torch.__version__}, CUDA={torch.cuda.is_available()}, '"
        "f'GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"NONE\"}')"
    ])

    if code == 0:
        print("\n✅ Setup concluído!")
    else:
        print("\n❌ Erro no setup. Veja mensagens acima.")
    return code


def cmd_check_cuda():
    """Verifica se PyTorch foi instalado e qual dispositivo será usado (GPU ou CPU)."""
    print("=" * 60)
    print("Verificando dispositivo de computacao...")
    print("=" * 60)
    
    check_code = """
import torch
print(f'PyTorch {torch.__version__}')
if torch.cuda.is_available():
    print(f'GPU disponivel: {torch.cuda.get_device_name(0)}')
    print('Treinamento sera RAPIDO')
else:
    print('GPU nao disponivel - usando CPU')
    print('Treinamento sera LENTO, mas vai funcionar')
"""
    
    code = run([sys.executable, "-c", check_code])
    
    return code


def cmd_preprocess(np_val: int | None = None) -> int:
    """Executa apenas a etapa de planejamento e pré-processamento.
    
    Args:
        np_val: Número de processos para pré-processamento (None = automático)
    
    Returns:
        Exit code (0 = sucesso, 1 = erro)
    """
    print("=" * 60)
    print(f"📐 Pré-processamento nnU-Net — Dataset {DATASET_ID}")
    print("=" * 60)

    # Verifica dataset
    dataset_dir = NNUNET_RAW_DIR / f"Dataset{DATASET_ID}_BoneLesions"
    if not dataset_dir.exists():
        print(f"❌ Dataset não encontrado: {dataset_dir}")
        print("   Execute primeiro: python converter_dataset.py")
        return 1

    images_tr = dataset_dir / "imagesTr"
    n_treino = len(list(images_tr.glob("*.nii.gz")))
    if n_treino == 0:
        print("❌ imagesTr/ está vazia! Nenhum caso de treino.")
        print("   Adicione máscaras (lesao.nii.gz) e rode converter_dataset.py")
        return 1
    print(f"   Casos de treino encontrados: {n_treino}")

    # Detecta se GPU está disponível
    cuda_check = subprocess.run([sys.executable, "-c", 
                                 "import torch; print('GPU' if torch.cuda.is_available() else 'CPU')"],
                                capture_output=True, text=True)
    usando_gpu = cuda_check.returncode == 0 and "GPU" in cuda_check.stdout
    
    if usando_gpu:
        print("   Dispositivo: GPU")
    else:
        print("   Dispositivo: CPU")
    
    # Cria pastas
    NNUNET_PREPROC_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Plan and preprocess
    print("\n📐 Executando planejamento e pré-processamento...")
    num_processos = detectar_num_cores(manual_np=np_val)
    
    # Força PyTorch a usar CPU se CUDA não estiver disponível
    env_preproc = definir_env()
    if not usando_gpu:
        env_preproc["CUDA_VISIBLE_DEVICES"] = ""
        # Força torch a usar CPU (workaround para erro de compilação)
        env_preproc["TORCH_DEVICE"] = "cpu"
    
    code = run(["nnUNetv2_plan_and_preprocess",
                "-d", DATASET_ID,
                "--verify_dataset_integrity",
                "-np", str(num_processos)], env=env_preproc)
    
    if code == 0:
        print(f"\n✅ Pré-processamento concluído!")
    else:
        print(f"\n❌ Erro no pré-processamento")
    
    return code


def cmd_treinar(fold: int = 0, todos_folds: bool = False, np_val: int | None = None, skip_preprocess: bool = False) -> int:
    """Roda treino nnU-Net, opcionalmente com pré-processamento.
    
    Args:
        fold: Fold a treinar (0-4)
        todos_folds: Se True, treina todos os 5 folds
        np_val: Número de processos para pré-processamento (None = automático)
        skip_preprocess: Se True, pula a etapa de pré-processamento
    
    Returns:
        Exit code (0 = sucesso, 1 = erro)
    """
    print("=" * 60)
    print(f"🚀  Treinamento nnU-Net — Dataset {DATASET_ID}")
    print("=" * 60)

    # Passo 1: Pré-processamento (opcional)
    if not skip_preprocess:
        print("\n📐 Etapa 1/2: Planejamento e pré-processamento...")
        code = cmd_preprocess(np_val=np_val)
        if code != 0:
            return code
    else:
        print("\n⏭️  Pulando pré-processamento (já foi executado)")

    # Verifica dataset
    dataset_dir = NNUNET_RAW_DIR / f"Dataset{DATASET_ID}_BoneLesions"
    if not dataset_dir.exists():
        print(f"❌ Dataset não encontrado: {dataset_dir}")
        print("   Execute primeiro: python converter_dataset.py")
        return 1

    # Detecta se GPU está disponível
    cuda_check = subprocess.run([sys.executable, "-c", 
                                 "import torch; print('GPU' if torch.cuda.is_available() else 'CPU')"],
                                capture_output=True, text=True)
    usando_gpu = cuda_check.returncode == 0 and "GPU" in cuda_check.stdout
    
    if not skip_preprocess:
        if not usando_gpu:
            print("")
            print("   AVISO: O treinamento em CPU pode levar DIAS ou SEMANAS!")
            print("   Se quer treinar rapido, instale uma GPU NVIDIA CUDA.")
            print("")
            print("⚠️ Rodando em CPU - continuando automaticamente...")
    
    # Cria pastas
    NNUNET_PREPROC_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Passo 2: Treino
    print("\n🧠 Etapa 2/2: Treinamento...")
    folds = list(range(5)) if todos_folds else [fold]
    for f in folds:
        print(f"\n   Treinando fold {f}...")
        
        # Força PyTorch a usar CPU se CUDA não estiver disponível
        env_train = definir_env()
        if not usando_gpu:
            env_train["CUDA_VISIBLE_DEVICES"] = ""
            env_train["TORCH_DEVICE"] = "cpu"
        
        code = run(["nnUNetv2_train",
                    DATASET_ID, "3d_fullres", str(f),
                    "--npz"], env=env_train)
        if code != 0:
            print(f"❌ Erro no fold {f}")
            return code

    print(f"\n✅ Treino concluído!")
    print(f"   Modelo salvo em: {RESULTS_DIR}")
    return 0


def cmd_avaliar():
    """Avalia o modelo e mostra o Dice Score."""
    print("=" * 60)
    print("📊  Avaliação do modelo")
    print("=" * 60)

    env = definir_env()
    return run(["nnUNetv2_find_best_configuration",
                DATASET_ID, "-c", "3d_fullres"], env=env)


def cmd_predict():
    env = definir_env()
    
    return run([
        "nnUNetv2_predict",
        "-i", str(NNUNET_RAW_DIR / "Dataset001_BoneLesions" / "imagesTs"),
        "-o", str(PROJECT_ROOT / "out"),
        "-d", "Dataset001_BoneLesions",
        "-c", "3d_fullres",
        "-f", "0",
        "-chk", "checkpoint_best.pth"
    ], env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Setup e treino local nnU-Net com GPU"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--setup",    action="store_true",
                       help="Instala PyTorch CUDA + nnU-Net")
    group.add_argument("--check-cuda", action="store_true",
                       help="Verifica se CUDA está disponível")
    group.add_argument("--preprocess", action="store_true",
                       help="Executa apenas plan_and_preprocess")
    group.add_argument("--treinar",  action="store_true",
                       help="Roda preprocess + treino (use --skip-preprocess para pular preprocess)")
    group.add_argument("--avaliar",  action="store_true",
                       help="Avalia o modelo treinado (Dice Score)")
    group.add_argument("--predict",  action="store_true",
                       help="Roda inferência no conjunto de teste (imagesTs)")

    parser.add_argument("--fold",    type=int, default=0,
                        help="Fold a treinar (0-4, padrão: 0)")
    parser.add_argument("--todos-folds", action="store_true",
                        help="Treinar os 5 folds sequencialmente")
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="Pula a etapa de pré-processamento (usa --treinar --skip-preprocess)")
    parser.add_argument("--np", type=int, default=None,
                        help="Número de processos para pré-processamento (padrão: 50%% dos cores)")
    parser.add_argument("--cuda", type=str, default=None, 
                        choices=["cu118", "cu121", "cpu"],
                        help="Versão CUDA (cu118=CUDA 11.8, cu121=CUDA 12.1, cpu=CPU only)")
    args = parser.parse_args()

    if args.setup:
        sys.exit(cmd_setup(cuda_version=args.cuda))
    elif args.check_cuda:
        sys.exit(cmd_check_cuda())
    elif args.preprocess:
        sys.exit(cmd_preprocess(np_val=args.np))
    elif args.treinar:
        sys.exit(cmd_treinar(fold=args.fold, todos_folds=args.todos_folds, np_val=args.np, skip_preprocess=args.skip_preprocess))
    elif args.avaliar:
        sys.exit(cmd_avaliar())
    elif args.predict:
        sys.exit(cmd_predict())
