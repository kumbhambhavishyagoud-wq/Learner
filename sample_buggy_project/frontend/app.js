// Frontend for the demo shop. It calls the API routes in backend/main.py.

async function loadOrders() {
  const response = await fetch("/orders");
  const data = await response.json();
  renderOrders(data.orders);
}

function renderOrders(orders) {
  const list = document.getElementById("orders");
  list.innerHTML = orders.map(orderRow).join("");
}

function orderRow(order) {
  return `<li>${order.item} - ${formatPrice(order.price)}</li>`;
}

function formatPrice(value) {
  return "$" + value.toFixed(2);
}

async function createOrder(item, qty) {
  const response = await fetch("/orders", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ item, qty }),
  });
  return response.json();
}

export { loadOrders, createOrder };
