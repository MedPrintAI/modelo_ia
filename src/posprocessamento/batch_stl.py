import os
import argparse
from mesh_generation import mask_to_stl


def process_folder(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    files = [f for f in os.listdir(input_dir) if f.endswith(".nii.gz")]

    print(f"Encontrados {len(files)} arquivos")

    for f in files:
        in_path = os.path.join(input_dir, f)
        osso_name = f.replace(".nii.gz", "_osso.stl")
        fratura_name = f.replace(".nii.gz", "_fratura.stl")
        osso_path = os.path.join(output_dir, osso_name)
        fratura_path = os.path.join(output_dir, fratura_name)

        try:
            mask_to_stl(
                mask_nifti_path=in_path,
                output_stl_path=osso_path,
                smoothing_iterations=5,
                smoothing_factor=0.5,
                verbose=True
            )

            # osso
            mask_to_stl(
                mask_nifti_path=in_path,
                output_stl_path=osso_path,
                target_label=1
            )

            # fratura
            mask_to_stl(
                mask_nifti_path=in_path,
                output_stl_path=fratura_path,
                target_label=2
            )

            
        except Exception as e:
            print(f"Erro em {f}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()

    process_folder(args.input, args.output)