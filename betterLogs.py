import re
import sys

def extract_metrics_from_log(log_content):
    """
    Estrae le metriche di training e validation da un log di training.
    
    Args:
        log_content (str): Contenuto del log come stringa
    
    Returns:
        list: Lista di dizionari con le metriche per ogni epoca
    """
    metrics = []
    
    # Pattern per metriche di training (alla fine di ogni epoca)
    train_pattern = r'\[Epoch (\d+)/\d+\] Train Loss: ([\d.]+)  MAE: ([\d.]+)  rmse: ([\d.]+)  s1: ([\d.]+)  delta1: ([\d.]+)'
    
    # Pattern per metriche di validation (alla fine di ogni epoca)
    val_pattern = r'\[Epoch (\d+)/\d+\] Val   Loss: ([\d.]+)  MAE: ([\d.]+)  rmse: ([\d.]+)  s1: ([\d.]+)  delta1: ([\d.]+)'
    
    # Pattern per il salvataggio del best model (opzionale)
    best_model_pattern = r'\[\*\] Saved best model \(MAE=([\d.]+)\)'
    
    lines = log_content.split('\n')
    
    current_epoch_metrics = {}
    
    for i, line in enumerate(lines):
        # Cerca metriche di training
        train_match = re.search(train_pattern, line)
        if train_match:
            epoch = int(train_match.group(1))
            current_epoch_metrics['epoch'] = epoch
            current_epoch_metrics['train_loss'] = float(train_match.group(2))
            current_epoch_metrics['train_mae'] = float(train_match.group(3))
            current_epoch_metrics['train_rmse'] = float(train_match.group(4))
            current_epoch_metrics['train_s1'] = float(train_match.group(5))
            current_epoch_metrics['train_delta1'] = float(train_match.group(6))
        
        # Cerca metriche di validation
        val_match = re.search(val_pattern, line)
        if val_match:
            epoch = int(val_match.group(1))
            current_epoch_metrics['epoch'] = epoch
            current_epoch_metrics['val_loss'] = float(val_match.group(2))
            current_epoch_metrics['val_mae'] = float(val_match.group(3))
            current_epoch_metrics['val_rmse'] = float(val_match.group(4))
            current_epoch_metrics['val_s1'] = float(val_match.group(5))
            current_epoch_metrics['val_delta1'] = float(val_match.group(6))
            
            # Quando troviamo entrambe le metriche per la stessa epoca, le aggiungiamo alla lista
            if current_epoch_metrics and 'epoch' in current_epoch_metrics:
                metrics.append(current_epoch_metrics.copy())
                current_epoch_metrics = {}
        
        # Cerca il best model (opzionale)
        best_match = re.search(best_model_pattern, line)
        if best_match and metrics:
            best_mae = float(best_match.group(1))
            metrics[-1]['best_mae'] = best_mae
    
    return metrics

def print_metrics_table(metrics):
    """
    Stampa le metriche in formato tabella.
    
    Args:
        metrics (list): Lista di dizionari con le metriche
    """
    if not metrics:
        print("Nessuna metrica trovata nel log.")
        return
    
    print("\n" + "="*120)
    print(f"{'Epoca':^6} | {'Train Loss':^10} | {'Train MAE':^10} | {'Train RMSE':^10} | {'Val Loss':^10} | {'Val MAE':^10} | {'Val RMSE':^10} | {'Best MAE':^10}")
    print("="*120)
    
    for m in metrics:
        print(f"{m['epoch']:^6} | {m['train_loss']:>10.4f} | {m['train_mae']:>10.4f} | {m['train_rmse']:>10.4f} | "
              f"{m.get('val_loss', 0):>10.4f} | {m.get('val_mae', 0):>10.4f} | {m.get('val_rmse', 0):>10.4f} | "
              f"{m.get('best_mae', '-'):>10}")
    
    print("="*120 + "\n")

def main():
    # Leggi il log dal file (opzionale)
    # Se vuoi leggere da un file, decommenta queste righe:
    # if len(sys.argv) > 1:
    #     with open(sys.argv[1], 'r') as f:
    #         log_content = f.read()
    # else:
    #     print("Usage: python script.py <log_file>")
    #     sys.exit(1)
    
    # Per test, usa il log fornito (sostituisci con la lettura da file)
    log_content = sys.stdin.read()
    
    if not log_content:
        print("Nessun log ricevuto. Inserisci il log tramite pipe o leggilo da file.")
        print("Esempio: python script.py < log.txt")
        sys.exit(1)
    
    # Estrai le metriche
    metrics = extract_metrics_from_log(log_content)
    
    # Stampa i risultati
    print_metrics_table(metrics)
    
    # Stampa anche un riepilogo dei migliori risultati
    if metrics:
        best_train_mae = min(m['train_mae'] for m in metrics)
        best_val_mae = min(m.get('val_mae', float('inf')) for m in metrics if 'val_mae' in m)
        
        print("\n📊 Riepilogo:")
        print(f"  - Migliore Train MAE: {best_train_mae:.4f}")
        print(f"  - Migliore Val MAE:   {best_val_mae:.4f}")
        
        best_epoch = next((m['epoch'] for m in metrics if m.get('val_mae', float('inf')) == best_val_mae), None)
        if best_epoch:
            print(f"  - Migliore epoca per Val MAE: {best_epoch}")

if __name__ == "__main__":
    main()