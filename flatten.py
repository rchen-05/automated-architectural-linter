import os
import shutil
import argparse

def flatten_repository(source_dir, target_dir):
    if not os.path.exists(source_dir):
        print(f"Error: Source directory '{source_dir}' not found.")
        return

    print(f"Source: {source_dir}")
    print(f"Target: {target_dir}")
    
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir)
    
    file_count = 0
    
    for root, dirs, files in os.walk(source_dir):
        # Ignore hidden directories (.git), target directory, and __pycache__
        abs_root = os.path.abspath(root)
        abs_target = os.path.abspath(target_dir)
        
        if ".git" in root or "__pycache__" in root or abs_root.startswith(abs_target):
            continue
            
        for file in files:
            if file.endswith(".py") and file not in ["flatten.py", "mapper.py", "architect.py", "validator.py"]:
                
                full_path = os.path.join(root, file)
                
                # Apply name-mangling algorithm (Implementation §Stage 0)
                rel_path = os.path.relpath(root, source_dir)
                
                if rel_path == ".":
                    new_name = file
                else:
                    prefix = rel_path.replace(os.sep, "_")
                    new_name = f"{prefix}_{file}"
                
                target_path = os.path.join(target_dir, new_name)
                
                shutil.copy2(full_path, target_path)
                file_count += 1
                
    print(f"\nSuccess! Flattened {file_count} files into '{target_dir}/'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flatten a Python repository structure into a single directory for graph analysis.")
    
    parser.add_argument("source", help="The root directory of the repository you want to flatten")
    parser.add_argument("target", help="The destination directory where flattened files will be created")
    
    args = parser.parse_args()
    
    flatten_repository(args.source, args.target)