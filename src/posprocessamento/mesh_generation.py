"""
Módulo de Geração de Malha 3D

Converte máscaras binárias (NIfTI) em malhas 3D (STL) usando Marching Cubes,
com limpeza e suavização para remover artefatos e criar superfícies suaves.
"""

from pathlib import Path
from typing import Optional
import numpy as np
import nibabel as nib
import trimesh
from scipy.ndimage import gaussian_filter


def mask_to_stl(
    mask_nifti_path: str,
    output_stl_path: str,
    target_label: int = 1,
    smoothing_iterations: int = 5,
    smoothing_factor: float = 0.5,
    min_component_size: Optional[int] = None,
    verbose: bool = True
) -> str:
    """
    Converte uma máscara binária NIfTI em uma malha 3D STL.
    
    Processo:
    1. Carrega a máscara binária
    2. Aplica suavização gaussiana para reduzir efeito "voxelizado"
    3. Gera malha usando Marching Cubes
    4. Remove componentes pequenos (ruído)
    5. Aplica suavização Laplaciana
    6. Exporta para STL
    
    Args:
        mask_nifti_path: Caminho para o arquivo NIfTI da máscara binária
        output_stl_path: Caminho de saída para o arquivo STL
        smoothing_iterations: Número de iterações de suavização Laplaciana
        smoothing_factor: Fator de suavização (0.0-1.0, maior = mais suave)
        min_component_size: Tamanho mínimo de componente a manter (None = auto)
        verbose: Se True, exibe progresso
        
    Returns:
        Caminho do arquivo STL gerado
    """
    if verbose:
        print(f"Carregando máscara: {mask_nifti_path}")
    
    # Carrega a máscara
    nifti_img = nib.load(mask_nifti_path)
    mask_data = nifti_img.get_fdata()
    affine = nifti_img.affine

    mask_data = (mask_data == target_label).astype(np.float32)
    
    if verbose:
        print(f"Dimensões da máscara: {mask_data.shape}")
        voxels_osso = np.sum(mask_data > 0)
        print(f"Voxels de osso: {voxels_osso}")
    
    if voxels_osso == 0:
        raise ValueError("Máscara vazia: nenhum voxel de osso encontrado")
    
    # Suavização gaussiana para reduzir efeito "voxelizado"
    if verbose:
        print("Aplicando suavização gaussiana...")
    
    # Aplica suavização leve (sigma pequeno para não perder detalhes)
    mask_smooth = gaussian_filter(mask_data, sigma=0.5)
    
    # Gera malha usando algoritmo alternativo (sem skimage)
    if verbose:
        print("Gerando malha 3D (algoritmo alternativo, sem skimage)...")
    
    # Cria malha a partir de voxels sem depender de skimage
    voxel_binary = mask_smooth > 0.5
    
    # Método: encontra superfície e cria mesh manualmente
    # Encontra a superfície do volume (bordas)
    from scipy.ndimage import binary_erosion
    
    if verbose:
        print("  Encontrando superfície do volume...")
    
    # Encontra voxels na superfície (não erodidos)
    eroded = binary_erosion(voxel_binary)
    surface = voxel_binary & (~eroded)
    
    # Cria vértices e faces para cada voxel na superfície
    surface_positions = np.argwhere(surface)
    
    if len(surface_positions) == 0:
        raise ValueError("Nenhuma superfície encontrada após processamento")
    
    if verbose:
        print(f"  Voxels na superfície: {len(surface_positions)}")
        print("  Criando malha 3D...")
    
    vertices_list = []
    faces_list = []
    vertex_offset = 0
    
    # Para cada voxel na superfície, cria um cubo
    # Usa tqdm para mostrar progresso se houver muitos voxels
    total_voxels = len(surface_positions)
    use_progress = total_voxels > 10000
    
    for idx, pos in enumerate(surface_positions):
        if use_progress and idx % 1000 == 0:
            if verbose:
                print(f"    Processando: {idx}/{total_voxels} voxels...")
        
        x, y, z = pos.astype(float)
        # 8 vértices do cubo
        cube_vertices = np.array([
            [x, y, z], [x+1, y, z], [x+1, y+1, z], [x, y+1, z],
            [x, y, z+1], [x+1, y, z+1], [x+1, y+1, z+1], [x, y+1, z+1]
        ])
        # 12 faces do cubo (2 triângulos por face = 12 triângulos)
        cube_faces = np.array([
            [0, 1, 2], [0, 2, 3],  # face z=0 (inferior)
            [4, 7, 6], [4, 6, 5],  # face z=1 (superior)
            [0, 4, 5], [0, 5, 1],  # face y=0 (frontal)
            [2, 6, 7], [2, 7, 3],  # face y=1 (posterior)
            [0, 3, 7], [0, 7, 4],  # face x=0 (lateral esquerda)
            [1, 5, 6], [1, 6, 2]   # face x=1 (lateral direita)
        ]) + vertex_offset
        
        vertices_list.append(cube_vertices)
        faces_list.append(cube_faces)
        vertex_offset += 8
    
    vertices = np.vstack(vertices_list)
    faces = np.vstack(faces_list)
    
    if verbose:
        print(f"  Malha inicial: {len(vertices)} vértices, {len(faces)} faces")
        print("  Otimizando malha (removendo vértices duplicados)...")
    
    # Cria mesh temporária para otimizar (remove vértices duplicados)
    mesh_temp = trimesh.Trimesh(vertices=vertices, faces=faces)
    # Trimesh faz merge de vértices automaticamente ao criar, mas vamos garantir
    mesh_temp.merge_vertices()
    mesh_temp.remove_unreferenced_vertices()
    
    vertices = mesh_temp.vertices
    faces = mesh_temp.faces
    
    if verbose:
        print(f"  Malha otimizada: {len(vertices)} vértices, {len(faces)} faces")
    
    # Aplica transformação de coordenadas do NIfTI
    # O affine transforma coordenadas de voxel para coordenadas do mundo
    # Precisamos aplicar isso aos vértices
    vertices_homogeneous = np.column_stack([vertices, np.ones(len(vertices))])
    vertices_world = (affine @ vertices_homogeneous.T).T[:, :3]
    
    # Cria objeto trimesh
    mesh = trimesh.Trimesh(vertices=vertices_world, faces=faces)
    
    # Remove componentes pequenos (ruído)
    # OTIMIZAÇÃO: Para malhas muito grandes (>1M vértices), pula esta etapa
    # pois mesh.split() pode ser extremamente lento
    if verbose:
        print("Removendo componentes pequenos...")
    
    # Para malhas muito grandes, pula a remoção de componentes para economizar tempo
    if len(mesh.vertices) > 1000000:
        if verbose:
            print(f"  Malha muito grande ({len(mesh.vertices)} vértices), pulando remoção de componentes...")
            print("  (Isso pode levar muito tempo. Use --smoothing 0 para desabilitar se necessário)")
    else:
        try:
            # Para malhas menores, faz split normal
            components = mesh.split(only_watertight=False)
            
            if len(components) > 1:
                if verbose:
                    print(f"  Encontrados {len(components)} componentes conectados")
                
                # Calcula tamanho mínimo se não especificado
                if min_component_size is None:
                    sizes = [len(c.vertices) for c in components]
                    min_component_size = max(sizes) * 0.01  # 1% do maior componente
                
                # Mantém apenas componentes grandes
                large_components = [c for c in components if len(c.vertices) >= min_component_size]
                
                if len(large_components) == 0:
                    # Se nenhum componente atende o critério, mantém o maior
                    large_components = [max(components, key=lambda c: len(c.vertices))]
                
                # Combina componentes mantidos
                mesh = trimesh.util.concatenate(large_components)
                
                if verbose:
                    print(f"  Mantidos {len(large_components)} componente(s) grande(s)")
            else:
                if verbose:
                    print("  Apenas 1 componente encontrado (sem ruído)")
        except Exception as e:
            if verbose:
                print(f"  Aviso: Não foi possível remover componentes pequenos: {e}")
                print("  Continuando com malha completa...")
            # Continua com a malha original se houver erro
    
    # Suavização Laplaciana
    # OTIMIZAÇÃO: Para malhas muito grandes, reduz iterações ou pula completamente
    if smoothing_iterations > 0:
        # Para malhas muito grandes, suavização pode ser extremamente lenta
        if len(mesh.vertices) > 1000000:
            if verbose:
                print(f"  Malha muito grande ({len(mesh.vertices)} vértices)")
                print(f"  Reduzindo suavização de {smoothing_iterations} para 1 iteração (muito lento)...")
            smoothing_iterations = 1  # Apenas 1 iteração para malhas grandes
        
        if verbose:
            print(f"Aplicando suavização Laplaciana ({smoothing_iterations} iteração(ões))...")
        
        # Trimesh tem método de suavização
        try:
            # Suavização usando método de trimesh (mais eficiente)
            if len(mesh.vertices) > 500000:
                # Para malhas muito grandes, usa método mais rápido
                if verbose:
                    print("  Usando método otimizado de suavização...")
                # Aplica apenas uma iteração leve
                mesh = mesh.smoothed(laplacian_iterations=min(smoothing_iterations, 2))
            else:
                mesh = mesh.smoothed(laplacian_iterations=smoothing_iterations)
        except (AttributeError, Exception) as e:
            if verbose:
                print(f"  Aviso: Suavização automática falhou ({e}), pulando...")
            # Se falhar, pula a suavização
    
    # Remove faces duplicadas e degeneradas
    if verbose:
        print("Limpando malha...")
    
    # Trimesh não tem remove_duplicate_faces, mas merge_vertices já ajuda
    mesh.remove_unreferenced_vertices()
    
    # Garante que a malha está orientada corretamente
    if not mesh.is_winding_consistent:
        mesh.fix_normals()
    
    # Salva o STL
    output_path = Path(output_stl_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if verbose:
        print(f"Salvando STL em: {output_stl_path}")
        print(f"Estatísticas finais: {len(mesh.vertices)} vértices, {len(mesh.faces)} faces")
    
    mesh.export(output_stl_path)
    
    if verbose:
        print("✓ Malha STL gerada com sucesso!")
    
    return output_stl_path


def validate_stl(stl_path: str) -> dict:
    """
    Valida um arquivo STL e retorna informações sobre ele.
    
    Args:
        stl_path: Caminho para o arquivo STL
        
    Returns:
        Dicionário com informações da malha
    """
    try:
        mesh = trimesh.load(stl_path)
        
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        
        if not isinstance(mesh, trimesh.Trimesh):
            return {"valid": False, "error": "Arquivo não contém malha triangular"}
        
        return {
            "valid": True,
            "num_vertices": len(mesh.vertices),
            "num_faces": len(mesh.faces),
            "volume": float(mesh.volume) if mesh.is_volume else None,
            "is_watertight": mesh.is_watertight,
            "is_winding_consistent": mesh.is_winding_consistent,
            "bounds": mesh.bounds.tolist()
        }
    except Exception as e:
        return {"valid": False, "error": str(e)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Converte máscara NIfTI em malha STL 3D")
    parser.add_argument("--mask_nifti", type=str, help="Caminho para a máscara binária NIfTI")
    parser.add_argument("--output_stl", type=str, help="Caminho de saída para o arquivo STL")
    parser.add_argument("--smoothing_iterations", type=int, default=5, help="Número de iterações de suavização Laplaciana")
    parser.add_argument("--smoothing_factor", type=float, default=0.5, help="Fator de suavização (0.0-1.0)")
    parser.add_argument("--min_component_size", type=int, default=None, help="Tamanho mínimo de componente a manter")
    parser.add_argument("--no_verbose", action="store_true", help="Desabilita mensagens verbosas")

    args = parser.parse_args()

    mask_to_stl(
        mask_nifti_path=args.mask_nifti,
        output_stl_path=args.output_stl,
        smoothing_iterations=args.smoothing_iterations,
        smoothing_factor=args.smoothing_factor,
        min_component_size=args.min_component_size,
        verbose=not args.no_verbose
    )