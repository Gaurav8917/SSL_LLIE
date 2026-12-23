% route_a_start.m  -  Route A: smooth illumination Ls keeps the major structure, reflectance R = I / Ls keeps the rest.
% Enhancement is done on the illumination: output = R .* F(Ls)  =  I .* (F / Ls), a smooth gain map. No training.

low_path = '1.png';                                % dark input image
gt_path  = '1_gt.png';  % only used for the final comparison
eps_div  = 1e-4;                                   % small floor so we never divide by zero

I  = im2double(imread(low_path));                  % read the dark RGB image, values scaled to [0,1]
L0 = max(I, [], 3);                                % illumination, first guess: maximum of R, G, B

mask  = [1 -2 1; -2 4 -2; 1 -2 1];                 % Immerkaer 3x3 mask: ignores smooth content, keeps noise
immer = @(X) mean(abs(conv2(X, mask, 'valid')), 'all') * sqrt(pi/2) / 6;   % noise level of a map
sigma = immer(L0);                                 % noise level of L0: one number for the image

sigma_r = max(4 * sigma, 1e-4);                    % bilateral range width: changes smaller than about 4 x noise are smoothed away (go to R)
r = 4;  sigma_s = 2;                               % bilateral window radius and spatial width (pixels)
Lp = padarray(L0, [r r], 'replicate');             % pad borders by repeating edge pixels
[h, w] = size(L0);                                 % image height and width
num = zeros(h, w);  den = zeros(h, w);             % running sums of weighted values and of weights
for dy = -r:r                                      % loop over vertical offsets in the window
    for dx = -r:r                                  % loop over horizontal offsets in the window
        nb  = Lp(r+1+dy : r+dy+h, r+1+dx : r+dx+w);                                       % neighbour value at offset (dy,dx)
        wgt = exp(-(dx^2 + dy^2) / (2*sigma_s^2)) .* exp(-(nb - L0).^2 / (2*sigma_r^2));  % space weight x similarity weight
        num = num + wgt .* nb;                     % add weighted neighbour
        den = den + wgt;                           % add weight
    end
end
Ls = num ./ den;                                   % smoothed illumination: keeps only the major structure

R = I ./ max(Ls, eps_div);                         % reflectance = input / smooth illumination: keeps texture, fine edges, colour (and noise)

valid = L0 >= eps_div;                             % pixels that are not pure black
for c = 1:3                                        % pure black pixels have R = 0 and would stay black specks: fill them from neighbours
    Rc   = R(:,:,c);                               % this channel of R
    fill = imgaussfilt(Rc .* valid, 2) ./ max(imgaussfilt(double(valid), 2), 1e-3);   % average of nearby known values
    Rc(~valid) = fill(~valid);                     % use it only at black pixels
    R(:,:,c) = Rc;                                 % store back
end

m   = max(mean(L0(:)), eps_div);                   % mean brightness of L0
psi = 10 + (1 - m) / m;                            % darker image gives larger psi, so stronger brightening
F   = (2/pi) * atan(psi * Ls);                     % enhanced illumination: brightness target built from the smooth Ls

R_start = min(max(R .* F, 0), 1);                  % enhanced image = reflectance x enhanced illumination, clipped to [0,1]
L_start = min(max(Ls ./ max(F, eps_div), 0), 1);   % bookkeeping map: R_start .* L_start gives back the input I

hp = @(X) mean2(abs(X - imgaussfilt(X, 1))) / mean2(X);   % fine-detail amount, divided by mean brightness
gt = im2double(imread(gt_path));                   % reference image, used only for measuring
fprintf('hp reference       : %.4f\n', hp(max(gt, [], 3)));          % target for fine detail
fprintf('hp R_start         : %.4f\n', hp(max(R_start, [], 3)));     % ours; far above the reference would mean noise
fprintf('noise reference    : %.4f\n', immer(max(gt, [], 3)));       % noise level of the reference
fprintf('noise R_start      : %.4f\n', immer(max(R_start, [], 3)));  % noise level of ours (same measure)
fprintf('mean brightness ref / ours: %.3f / %.3f\n', mean(gt(:)), mean(R_start(:)));   % exposure check
fprintf('hp L_start         : %.4f\n', hp(L_start));                 % should now be low: L_start is smooth
fprintf('mean |R_start*L_start - I| : %.4f\n', mean(abs(R_start .* L_start - I), 'all'));   % bookkeeping check

imwrite(R_start, 'R_start_routeA.png');            % save the result
figure; imshow([I, repmat(Ls, [1 1 3]), min(R, 1), R_start]); title('input | Ls | R = I/Ls | R_start (enhanced)');   % look at each stage
