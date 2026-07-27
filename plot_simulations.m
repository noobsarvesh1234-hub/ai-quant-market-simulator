data = readmatrix('cpp_engine/terminal_prices.csv'); 

VaR_95 = prctile(data, 5);
mean_price = mean(data);

figure('Color', [1 1 1]);
histogram(data, 50, 'FaceColor', '#00ffcc', 'EdgeColor', '#020617');

title(['10,000 Path Monte Carlo & 95% VaR: $', num2str(VaR_95, '%.2f')], 'FontSize', 14);
xlabel('Simulated Terminal Price ($)', 'FontSize', 12);
ylabel('Frequency', 'FontSize', 12);
grid on;
set(gca, 'GridLineStyle', ':', 'GridAlpha', 0.5);

xline(VaR_95, 'r--', 'LineWidth', 2, 'Label', '95% Worst Case (VaR)');
xline(mean_price, 'k-', 'LineWidth', 1.5, 'Label', 'Expected Mean');