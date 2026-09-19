import ast
import os
import glob
import json

src_files = [
    'src/data/market_data.py',
    'src/data/synthetic.py',
    'src/portfolio/optimizers.py',
    'src/portfolio/sentiment_hrp.py',
    'src/nlp/news_fetcher.py',
    'src/nlp/models.py',
    'src/nlp/sentiment.py',
    'src/backtest/engine.py',
    'src/backtest/metrics.py',
    'src/backtest/statistics.py',
    'src/visualization/plots.py'
]

imports = set()
code_bodies = []

for filepath in src_files:
    if not os.path.exists(filepath):
        continue
    with open(filepath, 'r') as f:
        tree = ast.parse(f.read(), filename=filepath)
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # Skip internal imports
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('src'):
                continue
            imports.add(ast.get_source_segment(open(filepath).read(), node))
        else:
            # Classes, functions, assignments
            code_bodies.append(ast.get_source_segment(open(filepath).read(), node))

# Notebook logic (colab_runner.ipynb)
with open('colab_runner.ipynb', 'r') as f:
    nb = json.load(f)

notebook_code = []
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        # Clean up Jupyter magics and internal imports
        cleaned_source = []
        for line in source.split('\n'):
            if line.startswith('!') or line.startswith('%') or 'from src' in line:
                if '!mkdir' in line:
                    cleaned_source.append("os.makedirs('data/news', exist_ok=True)")
                    cleaned_source.append("os.makedirs('data/prices', exist_ok=True)")
                    cleaned_source.append("os.makedirs('output/models/finbert', exist_ok=True)")
                    cleaned_source.append("os.makedirs('output/models/finbert_tone', exist_ok=True)")
                    cleaned_source.append("os.makedirs('output/models/twitter_roberta', exist_ok=True)")
                    cleaned_source.append("os.makedirs('output/backtest', exist_ok=True)")
                    cleaned_source.append("os.makedirs('output/sensitivity', exist_ok=True)")
                continue
            cleaned_source.append(line)
        notebook_code.append('\n'.join(cleaned_source))

with open('colab_all_in_one.py', 'w') as f:
    f.write("# ==========================================\n")
    f.write("# SENTIMENT-HRP MONOLITHIC COLAB SCRIPT\n")
    f.write("# ==========================================\n\n")
    
    for imp in sorted(imports):
        if imp: f.write(imp + '\n')
    f.write('\nimport os\nimport shutil\n\n')
    
    f.write("# ==========================================\n")
    f.write("# CORE SRC CODE\n")
    f.write("# ==========================================\n\n")
    
    for body in code_bodies:
        if body: f.write(body + '\n\n')
        
    f.write("# ==========================================\n")
    f.write("# EXECUTION PIPELINE\n")
    f.write("# ==========================================\n\n")
    f.write("if __name__ == '__main__':\n")
    
    for block in notebook_code:
        for line in block.split('\n'):
            f.write("    " + line + '\n')
        f.write("\n")

print("Generated colab_all_in_one.py")
