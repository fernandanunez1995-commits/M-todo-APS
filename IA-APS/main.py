import pandas as pd  # Manejo de datos
from sklearn.preprocessing import LabelEncoder  # convierte categorias en valores numericos
from sklearn.tree import DecisionTreeClassifier # Para entrenar el modelo

# =========================
# CARGAR Datos
# =========================

data = pd.read_csv("Dataset_rutas.csv", sep=";", engine="python")



# =========================
# 🔄 TRANSFORMACIÓN
# =========================

le_distancia = LabelEncoder()
le_trafico = LabelEncoder()
le_clima = LabelEncoder()
le_ruta = LabelEncoder()

data['Distancia'] = le_distancia.fit_transform(data['Distancia'])
data['Trafico'] = le_trafico.fit_transform(data['Trafico'])
data['Clima'] = le_clima.fit_transform(data['Clima'])
data['Ruta'] = le_ruta.fit_transform(data['Ruta'])

print("\n=== DATASET TRANSFORMADO ===")
print(data)

# =========================
# 🤖 ENTRENAMIENTO
# =========================

X = data[['Distancia', 'Trafico', 'Clima']]
y = data['Ruta']

modelo = DecisionTreeClassifier()
modelo.fit(X, y)

print("\nModelo entrenado correctamente ✅")

# =========================
# 🧪 FUNCIÓN DE VALIDACIÓN
# =========================
#Sirve para verificar que el dato que ingresa el usuario sea correcto antes de usarlo en el modelo.
def validar_input(valor, clases, nombre):
    valor = valor.strip().lower()
    if valor not in clases:
        print(f"❌ Valor inválido para {nombre}")
        print(f"Valores permitidos: {list(clases)}")
        return None
    return valor

# =========================
# 🔮 PREDICCIÓN
# =========================

print("\n=== INGRESA LOS DATOS ===")

distancia_prueba = input("Distancia (corta/media/larga): ")
trafico_prueba = input("Tráfico (bajo/medio/alto): ")
clima_prueba = input("Clima (soleado/lluvia/nublado): ")

# Validar entradas
distancia_prueba = validar_input(distancia_prueba, le_distancia.classes_, "Distancia")
trafico_prueba = validar_input(trafico_prueba, le_trafico.classes_, "Tráfico")
clima_prueba = validar_input(clima_prueba, le_clima.classes_, "Clima")

if None in (distancia_prueba, trafico_prueba, clima_prueba):
    print("\n⚠️ Corrige los datos e intenta nuevamente.")
else:
    # Transformar
    distancia_num = le_distancia.transform([distancia_prueba])[0]
    trafico_num = le_trafico.transform([trafico_prueba])[0]
    clima_num = le_clima.transform([clima_prueba])[0]

    # Predecir
    ruta_predicha = modelo.predict([[distancia_num, trafico_num, clima_num]])

    # Convertir a texto
    ruta_texto = le_ruta.inverse_transform(ruta_predicha)

    # =========================
    # 🎯 RESULTADO FINAL
    # =========================

    print("\n=== 🚀 RESULTADO DE LA PREDICCIÓN ===")
    print(f"📍 Distancia: {distancia_prueba}")
    print(f"🚗 Tráfico: {trafico_prueba}")
    print(f"🌦️ Clima: {clima_prueba}")
    print(f"🛣️ Ruta recomendada: {ruta_texto[0]}")
